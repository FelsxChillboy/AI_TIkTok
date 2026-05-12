"""
Train a YOLOv8 detector for TikTok FYP UI elements.

Usage (from ``tiktok_ai_bot`` directory):

    python training/train_yolo.py --data training/dataset.yaml --model n --epochs 80

Dataset layout (YOLOv8 detection):

    dataset/
      images/
        train/
        val/
      labels/
        train/
        val/

Each label file is ``.txt`` with rows: ``class_id x_center y_center width height``
(values normalized 0–1 relative to image width/height).

Class order (``class_id``) must match ``detector.YOLO_CLASS_NAMES``:

    0 follow_button
    1 following_button
    2 username_area
    3 sponsored
    4 live_stream
    5 ad
    6 captcha
    7 warning_dialog
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 UI detector for TikTok bot")
    parser.add_argument("--data", type=Path, default=_ROOT / "training" / "dataset.yaml")
    parser.add_argument("--model", type=str, default="n", help="yolov8{n|s|m|l|x}")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--project", type=Path, default=_ROOT / "training" / "runs")
    parser.add_argument("--name", type=str, default="tiktok_ui")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = f"yolov8{args.model}.pt"
    model = YOLO(weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
    )

    best = args.project / args.name / "weights" / "best.pt"
    target = _ROOT / "models" / "tiktok_ui.pt"
    if best.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target)
        print(f"Copied best weights to {target.resolve()}")
    else:
        print("Training finished but best.pt not found; check runs directory.")


if __name__ == "__main__":
    main()
