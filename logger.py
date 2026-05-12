"""
Structured logging, follow audit trail, and screenshot helpers.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass
class FollowRecord:
    username: str
    ts: datetime
    source: str  # "yolo" | "ocr" | "unknown"


def setup_logging(log_dir: Path, level: int = logging.INFO) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "bot.log"

    logger = logging.getLogger("tiktok_ai_bot")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(level)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(level)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


class BotLogger:
    """High-level logging API used by the bot orchestrator."""

    def __init__(self, log_dir: Path) -> None:
        self._log = setup_logging(log_dir)
        self._follow_count = 0
        self._follow_log_path = log_dir / "follows.csv"
        if not self._follow_log_path.exists():
            self._follow_log_path.write_text("timestamp_iso,username,source\n", encoding="utf-8")

    @property
    def follow_count(self) -> int:
        return self._follow_count

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._log.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._log.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._log.error(msg, *args, **kwargs)

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._log.debug(msg, *args, **kwargs)

    def log_follow(self, record: FollowRecord) -> None:
        self._follow_count += 1
        line = f"{record.ts.astimezone(timezone.utc).isoformat()},{record.username},{record.source}\n"
        with self._follow_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        self.info("Follow #%s recorded: %s (%s)", self._follow_count, record.username, record.source)

    def save_screenshot(self, frame_bgr: np.ndarray, reason: str) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in reason)[:80]
        path = Path(__file__).resolve().parent / "screenshots" / f"{ts}_{safe}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import cv2

            cv2.imwrite(str(path), frame_bgr)
        except Exception as exc:  # pragma: no cover - defensive
            self.error("Failed to save screenshot: %s", exc)
        self.info("Screenshot saved: %s", path)
        return path
