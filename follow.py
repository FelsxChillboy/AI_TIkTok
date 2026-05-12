"""
High-level follow / skip decisions combining YOLO, OCR, and safety gates.
"""

from __future__ import annotations

import asyncio
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np

from anti_detection import CooldownController, DailyFollowLimiter, human_delay, occasional_pause
from config import BotConfig
from detector import Detection, YoloUiDetector
from logger import BotLogger, FollowRecord
from swipe import GestureController
from vision import OcrEngine, ScreenCapture, bgr_to_gray, crop_relative_bgr


@dataclass
class FrameDecision:
    action: str  # "follow" | "skip" | "swipe" | "stop"
    reason: str


class SafetyAnalyzer:
    """OCR + detection based halt conditions."""

    def __init__(self, cfg: BotConfig) -> None:
        self._keywords = tuple(k.lower() for k in cfg.safety.stop_keywords)

    def yolo_halt(self, dets: List[Detection]) -> Optional[str]:
        for d in dets:
            if d.cls_name in {"captcha", "warning_dialog"}:
                return f"yolo:{d.cls_name}"
        return None

    def ocr_halt(self, text: str) -> Optional[str]:
        lower = text.lower()
        for kw in self._keywords:
            if kw in lower:
                return f"ocr:{kw}"
        return None


_SKIP_OCR_FRAGMENTS = (
    "sponsored",
    "live",
    "ad",
    "advertisement",
    "promoted",
)


class FollowController:
    """
    Per-frame orchestration for FYP automation.

    Coordinates capture → inference → gestures with async-friendly blocking
    offloaded via ``asyncio.to_thread`` inside collaborators.
    """

    def __init__(
        self,
        cfg: BotConfig,
        capture: ScreenCapture,
        detector: YoloUiDetector,
        gestures: GestureController,
        log: BotLogger,
        limiter: DailyFollowLimiter,
        cooldown: CooldownController,
    ) -> None:
        self.cfg = cfg
        self.capture = capture
        self.detector = detector
        self.gestures = gestures
        self.log = log
        self.limiter = limiter
        self.cooldown = cooldown
        self.ocr = OcrEngine(lang=cfg.vision.ocr_lang, min_confidence=cfg.vision.ocr_confidence)
        self.safety = SafetyAnalyzer(cfg)

    def _extras_keyword_gate(self, description_text: str) -> bool:
        if not self.cfg.extras.keyword_allowlist:
            return True
        lower = description_text.lower()
        return any(k.lower() in lower for k in self.cfg.extras.keyword_allowlist)

    def _whitelist_username_gate(self, username: str) -> bool:
        if not self.cfg.extras.whitelist_mode:
            return True
        if not self.cfg.extras.keyword_allowlist:
            return False
        # In whitelist mode, treat allowlist as username tokens if they look like @handles.
        u = username.lower()
        return any(tok.strip("@").lower() in u for tok in self.cfg.extras.keyword_allowlist)

    def _blocklist_gate(self, username: str) -> bool:
        u = username.lower().strip()
        return not any(b == u or b in u for b in self.cfg.extras.username_blocklist)

    def _ocr_skip_heuristic(self, text: str) -> Optional[str]:
        lower = text.lower()
        for frag in _SKIP_OCR_FRAGMENTS:
            if frag in lower:
                return frag
        return None

    def _parse_username(self, dets: List[Detection], frame_bgr: np.ndarray) -> str:
        best = self.detector.best_of_class(dets, "username_area")
        roi = frame_bgr
        if best is not None:
            x0, y0, x1, y1 = [int(v) for v in best.xyxy]
            h, w = frame_bgr.shape[:2]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0:
                roi = frame_bgr[y0:y1, x0:x1]
        g = bgr_to_gray(roi)
        tokens = self.ocr.image_to_data(g)
        # Heuristic: pick longest alnum token resembling @handle
        candidates: List[str] = []
        for t in tokens:
            cleaned = re.sub(r"[^a-zA-Z0-9_.@]", "", t.text)
            if len(cleaned) >= 3:
                candidates.append(cleaned)
        if not candidates:
            blob = self.ocr.full_text(g)
            m = re.search(r"@[\w.]+", blob)
            if m:
                return m.group(0)
            return "unknown"
        candidates.sort(key=len, reverse=True)
        return candidates[0]

    async def _maybe_engagement(self, frame_bgr: np.ndarray) -> None:
        """Optional like / save / comment — conservative and off by default."""
        ex = self.cfg.extras
        if not (ex.auto_like or ex.auto_save or ex.auto_comment):
            return
        h, w = frame_bgr.shape[:2]
        # Coarse regions only; real coordinates should come from a trained model.
        if ex.auto_like:
            await self.gestures.tap_xy_async(w * random.uniform(0.88, 0.95), h * random.uniform(0.55, 0.72))
            await human_delay(0.2, 0.6)
        if ex.auto_save:
            await self.gestures.tap_xy_async(w * random.uniform(0.88, 0.95), h * random.uniform(0.78, 0.88))
            await human_delay(0.2, 0.6)
        if ex.auto_comment:
            # Comment panel flow is app-locale sensitive; keep as stub tap sequence.
            await self.gestures.tap_xy_async(w * random.uniform(0.88, 0.95), h * random.uniform(0.82, 0.92))
            await human_delay(0.4, 0.9)

    def _ocr_follow_region(self, frame_bgr: np.ndarray) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[str]]:
        """
        Fallback: find Follow / Following text in bottom ROI.

        Returns (xyxy in full-frame coords, state) where state in {"follow","following"}.
        """
        roi = crop_relative_bgr(frame_bgr, self.cfg.vision.follow_roi_rel)
        gray = bgr_to_gray(roi)
        tokens = self.ocr.image_to_data(gray)
        h_roi, w_roi = gray.shape[:2]
        for tok in tokens:
            tl = tok.text.lower()
            if "following" in tl:
                x0, y0, x1, y1 = tok.bbox_xyxy
                pad = 8
                fx0 = self.cfg.vision.follow_roi_rel[0] * frame_bgr.shape[1] + x0 - pad
                fy0 = self.cfg.vision.follow_roi_rel[1] * frame_bgr.shape[0] + y0 - pad
                fx1 = self.cfg.vision.follow_roi_rel[0] * frame_bgr.shape[1] + x1 + pad
                fy1 = self.cfg.vision.follow_roi_rel[1] * frame_bgr.shape[0] + y1 + pad
                return (fx0, fy0, fx1, fy1), "following"
            if tl == "follow" or tl.startswith("follow"):
                x0, y0, x1, y1 = tok.bbox_xyxy
                pad = 10
                fx0 = self.cfg.vision.follow_roi_rel[0] * frame_bgr.shape[1] + x0 - pad
                fy0 = self.cfg.vision.follow_roi_rel[1] * frame_bgr.shape[0] + y0 - pad
                fx1 = self.cfg.vision.follow_roi_rel[0] * frame_bgr.shape[1] + x1 + pad
                fy1 = self.cfg.vision.follow_roi_rel[1] * frame_bgr.shape[0] + y1 + pad
                return (fx0, fy0, fx1, fy1), "follow"
        return None, None

    async def process_frame(self) -> FrameDecision:
        try:
            frame = await self.capture.grab_frame_bgr_async()
            gray_full = bgr_to_gray(frame)
            full_text = await self.ocr.full_text_async(gray_full)

            halt = self.safety.ocr_halt(full_text)
            if halt:
                return FrameDecision("stop", halt)

            dets: List[Detection] = await self.detector.predict_async(frame)
            halt_y = self.safety.yolo_halt(dets)
            if halt_y:
                return FrameDecision("stop", halt_y)

            for cls in ("sponsored", "live_stream", "ad"):
                if self.detector.best_of_class(dets, cls) is not None:
                    return FrameDecision("swipe", f"skip:{cls}")

            skip_frag = self._ocr_skip_heuristic(full_text)
            if skip_frag:
                return FrameDecision("swipe", f"skip:ocr:{skip_frag}")

            if not self.limiter.can_follow():
                return FrameDecision("swipe", "daily_cap")

            username = self._parse_username(dets, frame)
            if not self._blocklist_gate(username):
                return FrameDecision("swipe", "blocklist")
            if not self._whitelist_username_gate(username):
                return FrameDecision("swipe", "whitelist_mode")
            if not self._extras_keyword_gate(full_text):
                return FrameDecision("swipe", "keyword_filter")

            follow_det = self.detector.best_of_class(dets, "follow_button")
            following_det = self.detector.best_of_class(dets, "following_button")
            source = "yolo"

            if following_det is not None:
                if follow_det is None or following_det.confidence + 0.02 >= follow_det.confidence:
                    return FrameDecision("swipe", "already_following")

            ocr_box: Optional[Tuple[float, float, float, float]] = None
            ocr_state: Optional[str] = None
            if follow_det is None:
                ocr_box, ocr_state = self._ocr_follow_region(frame)
                if ocr_state == "following":
                    return FrameDecision("swipe", "already_following_ocr")
                if ocr_state != "follow" or ocr_box is None:
                    return FrameDecision("skip", "no_follow_ui")

            if follow_det is not None:
                await self.gestures.tap_box_center_async(follow_det.xyxy)
            else:
                assert ocr_box is not None
                source = "ocr"
                await self.gestures.tap_box_center_async(ocr_box)

            self.limiter.register_follow()
            self.cooldown.register_success()
            self.log.log_follow(
                FollowRecord(username=username, ts=datetime.now(timezone.utc), source=source)
            )

            await human_delay(self.cfg.anti.post_follow_wait_min, self.cfg.anti.post_follow_wait_max)
            await self._maybe_engagement(frame)
            return FrameDecision("follow", "ok")

        except Exception as exc:  # pragma: no cover - runtime defensive
            self.log.error("Frame processing error: %s", exc)
            self.cooldown.register_error()
            await self.cooldown.maybe_cooldown()
            return FrameDecision("skip", f"error:{exc.__class__.__name__}")
