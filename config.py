"""
Central configuration for the TikTok vision bot.

Loads defaults suitable for development; override via environment variables
where noted, or edit values directly for local runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


@dataclass
class AppiumConfig:
    """Appium / UiAutomator2 session parameters."""

    server_url: str = field(
        default_factory=lambda: os.environ.get("APPIUM_SERVER_URL", "http://127.0.0.1:4723")
    )
    platform_name: str = "Android"
    automation_name: str = "UiAutomator2"
    device_udid: Optional[str] = field(
        default_factory=lambda: os.environ.get("ANDROID_SERIAL") or None
    )
    # International TikTok package; override for regional builds.
    app_package: str = field(
        default_factory=lambda: os.environ.get("TIKTOK_PACKAGE", "com.zhiliaoapp.musically")
    )
    app_activity: str = field(
        default_factory=lambda: os.environ.get("TIKTOK_ACTIVITY", "com.ss.android.ugc.aweme.splash.SplashActivity")
    )
    no_reset: bool = True
    new_command_timeout: int = 300


@dataclass
class VisionConfig:
    """Screen capture and OCR tuning."""

    frame_interval_sec: float = field(
        default_factory=lambda: _env_float("BOT_FRAME_INTERVAL", 1.5)
    )
    capture_method: str = field(
        default_factory=lambda: os.environ.get("BOT_CAPTURE_METHOD", "adb")
    )  # "adb" | "appium"
    ocr_confidence: float = field(
        default_factory=lambda: _env_float("BOT_OCR_CONFIDENCE", 60.0)
    )
    ocr_lang: str = "eng"
    # Region of interest (relative 0–1) for follow text OCR fallback.
    follow_roi_rel: tuple[float, float, float, float] = (0.05, 0.55, 0.95, 0.98)


@dataclass
class ModelConfig:
    """YOLOv8 UI model."""

    weights_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("BOT_YOLO_WEIGHTS", "")
        ).expanduser()
        if os.environ.get("BOT_YOLO_WEIGHTS")
        else Path(__file__).resolve().parent / "models" / "tiktok_ui.pt"
    )
    imgsz: int = field(default_factory=lambda: _env_int("BOT_YOLO_IMGSZ", 640))
    conf_threshold: float = field(
        default_factory=lambda: _env_float("BOT_YOLO_CONF", 0.35)
    )
    iou_threshold: float = field(
        default_factory=lambda: _env_float("BOT_YOLO_IOU", 0.45)
    )
    device: str = field(
        default_factory=lambda: os.environ.get("BOT_YOLO_DEVICE", "cpu")
    )


@dataclass
class AntiDetectionConfig:
    """Rate limits and pacing (use responsibly; respect platform policies)."""

    max_follows_per_day: int = field(
        default_factory=lambda: _env_int("BOT_MAX_FOLLOWS_DAY", 80)
    )
    min_action_delay_sec: float = field(
        default_factory=lambda: _env_float("BOT_MIN_DELAY", 0.8)
    )
    max_action_delay_sec: float = field(
        default_factory=lambda: _env_float("BOT_MAX_DELAY", 2.5)
    )
    post_follow_wait_min: float = 3.0
    post_follow_wait_max: float = 8.0
    cooldown_after_errors: int = 5
    cooldown_sec_min: float = 30.0
    cooldown_sec_max: float = 120.0
    occasional_pause_probability: float = 0.08
    occasional_pause_min_sec: float = 4.0
    occasional_pause_max_sec: float = 14.0


@dataclass
class SwipeConfig:
    """Vertical swipe gesture parameters."""

    swipe_speed_min_ms: int = field(
        default_factory=lambda: _env_int("BOT_SWIPE_MIN_MS", 220)
    )
    swipe_speed_max_ms: int = field(
        default_factory=lambda: _env_int("BOT_SWIPE_MAX_MS", 520)
    )
    swipe_fraction_min: float = 0.55
    swipe_fraction_max: float = 0.88


@dataclass
class SafetyConfig:
    """Keywords and patterns that trigger an immediate safe stop."""

    stop_keywords: tuple[str, ...] = (
        "captcha",
        "verify you are human",
        "suspicious activity",
        "log in",
        "login",
        "verification",
        "security check",
        "temporarily blocked",
        "confirm it's you",
    )


@dataclass
class ExtraFeaturesConfig:
    """Optional engagement features (disabled by default)."""

    auto_like: bool = field(default_factory=lambda: _env_bool("BOT_AUTO_LIKE", False))
    auto_save: bool = field(default_factory=lambda: _env_bool("BOT_AUTO_SAVE", False))
    auto_comment: bool = field(default_factory=lambda: _env_bool("BOT_AUTO_COMMENT", False))
    comment_text_pool: tuple[str, ...] = ("Nice!", "Great content", "🔥")
    keyword_allowlist: List[str] = field(
        default_factory=lambda: _parse_list(os.environ.get("BOT_KEYWORD_ALLOWLIST"))
    )
    username_blocklist: List[str] = field(
        default_factory=lambda: [x.lower() for x in _parse_list(os.environ.get("BOT_USERNAME_BLOCKLIST"))]
    )
    whitelist_mode: bool = field(
        default_factory=lambda: _env_bool("BOT_WHITELIST_MODE", False)
    )


@dataclass
class PathsConfig:
    """Filesystem layout."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    screenshots_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.screenshots_dir = self.root / "screenshots"
        self.logs_dir = self.root / "logs"
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class BotConfig:
    """Top-level bot configuration aggregate."""

    appium: AppiumConfig = field(default_factory=AppiumConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    anti: AntiDetectionConfig = field(default_factory=AntiDetectionConfig)
    swipe: SwipeConfig = field(default_factory=SwipeConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    extras: ExtraFeaturesConfig = field(default_factory=ExtraFeaturesConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    tap_offset_px_max: int = 12
    follow_timeout_sec: float = 25.0
    enable_dashboard: bool = field(
        default_factory=lambda: _env_bool("BOT_DASHBOARD", False)
    )


DEFAULT_CONFIG = BotConfig()
