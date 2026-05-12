"""
YOLOv8-based UI element detection with optional OCR-assisted heuristics.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Canonical class order should match training dataset / model export.
YOLO_CLASS_NAMES: Tuple[str, ...] = (
    "follow_button",
    "following_button",
    "username_area",
    "sponsored",
    "live_stream",
    "ad",
    "captcha",
    "warning_dialog",
)

NAME_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(YOLO_CLASS_NAMES)}


@dataclass
class Detection:
    cls_name: str
    confidence: float
    xyxy: Tuple[float, float, float, float]


class YoloUiDetector:
    """
    Wraps Ultralytics YOLO for TikTok UI classes.

    If weights are missing, ``enabled`` is False and callers should rely on OCR.
    """

    def __init__(
        self,
        weights: Path,
        conf: float,
        iou: float,
        imgsz: int,
        device: str,
    ) -> None:
        self.weights = weights
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self._model = None
        self.enabled = weights.exists()

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights))

    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        if not self.enabled:
            return []
        self._lazy_load()
        assert self._model is not None
        results = self._model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        out: List[Detection] = []
        if not results:
            return out
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return out
        xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        clss = r0.boxes.cls.cpu().numpy().astype(int)
        names = r0.names
        id_to_name: Dict[int, str]
        if isinstance(names, dict):
            id_to_name = {int(k): str(v) for k, v in names.items()}
        else:
            id_to_name = {i: str(n) for i, n in enumerate(names)}

        for i in range(xyxy.shape[0]):
            cid = int(clss[i])
            cname = id_to_name.get(cid, YOLO_CLASS_NAMES[cid] if cid < len(YOLO_CLASS_NAMES) else str(cid))
            box = tuple(float(x) for x in xyxy[i].tolist())
            out.append(Detection(cls_name=cname, confidence=float(confs[i]), xyxy=box))
        return out

    async def predict_async(self, frame_bgr: np.ndarray) -> List[Detection]:
        return await asyncio.to_thread(self.predict, frame_bgr)

    def best_of_class(self, dets: List[Detection], cls_name: str) -> Optional[Detection]:
        candidates = [d for d in dets if d.cls_name == cls_name]
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.confidence)
