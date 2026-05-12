"""
Live screen capture (ADB-first) and OCR helpers.

ADB screencap is typically lower latency than pulling pixels through Appium.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import cv2
import numpy as np

if TYPE_CHECKING:
    from adbutils import AdbDevice


@dataclass
class OcrToken:
    text: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]


class ScreenCapture:
    """
    Continuously grabs frames from an Android device.

    ``capture_method``:
        - ``adb``: adbutils fast screencap (recommended).
        - ``appium``: driver.get_screenshot_as_png() (fallback).
    """

    def __init__(
        self,
        device: Optional["AdbDevice"],
        appium_screenshot_fn: Optional[Callable[[], bytes]],
        capture_method: str = "adb",
    ) -> None:
        self._device = device
        self._appium_shot = appium_screenshot_fn
        self.capture_method = capture_method.lower().strip()
        self._last_ts = 0.0

    def set_appium_screenshot(self, fn: Optional[Callable[[], bytes]]) -> None:
        self._appium_shot = fn

    def grab_frame_bgr(self) -> np.ndarray:
        """Return current screen as BGR ``uint8`` HxWx3."""
        if self.capture_method == "appium" or self._device is None:
            if self._appium_shot is None:
                raise RuntimeError("Appium screenshot not available")
            png = self._appium_shot()
        else:
            png = self._device.screenshot(format="png")  # type: ignore[union-attr]

        arr = np.asarray(bytearray(png), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Failed to decode screenshot")
        return bgr

    async def grab_frame_bgr_async(self) -> np.ndarray:
        return await asyncio.to_thread(self.grab_frame_bgr)


class OcrEngine:
    """Thin pytesseract wrapper with confidence filtering."""

    def __init__(self, lang: str = "eng", min_confidence: float = 60.0) -> None:
        self.lang = lang
        self.min_confidence = min_confidence

    def image_to_data(self, gray: np.ndarray) -> List[OcrToken]:
        import pytesseract

        data = pytesseract.image_to_data(
            gray,
            lang=self.lang,
            output_type=pytesseract.Output.DICT,
        )
        tokens: List[OcrToken] = []
        n = len(data.get("text", []))
        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                continue
            if conf < self.min_confidence:
                continue
            x, y, w, h = (
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            )
            tokens.append(OcrToken(text=text, confidence=conf, bbox_xyxy=(x, y, x + w, y + h)))
        return tokens

    def full_text(self, gray: np.ndarray) -> str:
        import pytesseract

        return pytesseract.image_to_string(gray, lang=self.lang) or ""

    async def full_text_async(self, gray: np.ndarray) -> str:
        return await asyncio.to_thread(self.full_text, gray)


def crop_relative_bgr(frame_bgr: np.ndarray, rel: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x0 = int(max(0, min(w - 1, rel[0] * w)))
    y0 = int(max(0, min(h - 1, rel[1] * h)))
    x1 = int(max(1, min(w, rel[2] * w)))
    y1 = int(max(1, min(h, rel[3] * h)))
    return frame_bgr[y0:y1, x0:x1]


def bgr_to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
