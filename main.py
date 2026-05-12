"""
Async orchestrator: ADB capture, Appium gestures, vision pipeline, and safety stops.
"""

from __future__ import annotations

import asyncio
import signal
import sys
import time

import cv2
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from appium import webdriver
from appium.options.android import UiAutomator2Options

# Allow ``python main.py`` from this directory without installing as a package.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from anti_detection import CooldownController, DailyFollowLimiter, human_delay, occasional_pause
from config import BotConfig, DEFAULT_CONFIG
from detector import YoloUiDetector
from follow import FollowController, FrameDecision
from logger import BotLogger
from swipe import GestureController
from vision import ScreenCapture


@dataclass
class BotRuntimeState:
    """Optional dashboard / telemetry mirror (thread-safe enough for CPython GIL)."""

    last_preview_jpeg: Optional[bytes] = None
    last_decision: str = ""
    running: bool = False
    total_swipes: int = 0
    started_monotonic: float = field(default_factory=time.monotonic)


def _build_driver(cfg: BotConfig) -> webdriver.Remote:
    opts = UiAutomator2Options()
    opts.platform_name = cfg.appium.platform_name
    opts.automation_name = cfg.appium.automation_name
    if cfg.appium.device_udid:
        opts.udid = cfg.appium.device_udid
    opts.app_package = cfg.appium.app_package
    opts.app_activity = cfg.appium.app_activity
    opts.no_reset = cfg.appium.no_reset
    opts.set_capability("appium:newCommandTimeout", cfg.appium.new_command_timeout)
    return webdriver.Remote(cfg.appium.server_url, options=opts)


def _launch_tiktok_shell(device, package: str, activity: str) -> None:
    comp = f"{package}/{activity}"
    device.shell(["am", "start", "-c", "android.intent.category.LAUNCHER", "-n", comp])


class TikTokVisionBot:
    def __init__(self, cfg: BotConfig | None = None, runtime: Optional[BotRuntimeState] = None) -> None:
        self.cfg = cfg or DEFAULT_CONFIG
        self.runtime = runtime or BotRuntimeState()
        self._stop = asyncio.Event()
        self.log = BotLogger(self.cfg.paths.logs_dir)
        self._driver: Optional[webdriver.Remote] = None
        self._adb_device = None

    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        import adbutils

        adb = adbutils.AdbClient(host="127.0.0.1", port=5037)
        serial = self.cfg.appium.device_udid
        devices = adb.device_list()
        if not devices:
            raise RuntimeError("No ADB devices found. Enable USB debugging and authorize this PC.")
        self._adb_device = adb.device(serial) if serial else devices[0]
        self.log.info("ADB device: %s", self._adb_device.serial)

        self._driver = await asyncio.to_thread(_build_driver, self.cfg)
        self.log.info("Appium session started (%s)", self.cfg.appium.server_url)

        await asyncio.to_thread(
            _launch_tiktok_shell,
            self._adb_device,
            self.cfg.appium.app_package,
            self.cfg.appium.app_activity,
        )
        await human_delay(2.0, 4.0)

        capture = ScreenCapture(
            self._adb_device,
            appium_screenshot_fn=lambda: self._driver.get_screenshot_as_png(),
            capture_method=self.cfg.vision.capture_method,
        )

        detector = YoloUiDetector(
            weights=self.cfg.model.weights_path,
            conf=self.cfg.model.conf_threshold,
            iou=self.cfg.model.iou_threshold,
            imgsz=self.cfg.model.imgsz,
            device=self.cfg.model.device,
        )
        if not detector.enabled:
            self.log.warning(
                "YOLO weights not found at %s — OCR fallback only. Train a model (see training/).",
                self.cfg.model.weights_path,
            )

        gestures = GestureController(
            self._driver,
            self.cfg.swipe,
            self.cfg.tap_offset_px_max,
        )

        limiter = DailyFollowLimiter(
            self.cfg.paths.logs_dir / "daily_follow_state.json",
            self.cfg.anti.max_follows_per_day,
        )
        cooldown = CooldownController(
            self.cfg.anti.cooldown_after_errors,
            self.cfg.anti.cooldown_sec_min,
            self.cfg.anti.cooldown_sec_max,
        )

        controller = FollowController(
            self.cfg,
            capture,
            detector,
            gestures,
            self.log,
            limiter,
            cooldown,
        )

        self.runtime.running = True
        idle_since = time.monotonic()

        try:
            while not self._stop.is_set():
                await human_delay(self.cfg.anti.min_action_delay_sec, self.cfg.anti.max_action_delay_sec)
                await occasional_pause(
                    self.cfg.anti.occasional_pause_probability,
                    self.cfg.anti.occasional_pause_min_sec,
                    self.cfg.anti.occasional_pause_max_sec,
                )

                decision = await controller.process_frame()

                self.runtime.last_decision = f"{decision.action}:{decision.reason}"

                if self.cfg.enable_dashboard:
                    try:
                        preview = await capture.grab_frame_bgr_async()
                        small = cv2.resize(preview, (0, 0), fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
                        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                        if ok:
                            self.runtime.last_preview_jpeg = buf.tobytes()
                    except Exception:
                        pass

                if decision.action == "stop":
                    frame = await capture.grab_frame_bgr_async()
                    path = self.log.save_screenshot(frame, reason=f"SAFETY_{decision.reason}")
                    halt_path = self.cfg.paths.logs_dir / "SAFETY_HALT.txt"
                    halt_path.write_text(
                        f"Automation stopped.\nReason: {decision.reason}\nScreenshot: {path}\n",
                        encoding="utf-8",
                    )
                    self.log.error("Safety halt (%s). Screenshot: %s", decision.reason, path)
                    print("\a", flush=True)
                    break

                if decision.action == "follow":
                    await gestures.swipe_next_video_async()
                    self.runtime.total_swipes += 1
                    idle_since = time.monotonic()
                elif decision.action == "swipe":
                    await gestures.swipe_next_video_async()
                    self.runtime.total_swipes += 1
                    idle_since = time.monotonic()
                else:
                    if time.monotonic() - idle_since > self.cfg.follow_timeout_sec:
                        await gestures.swipe_next_video_async()
                        self.runtime.total_swipes += 1
                        idle_since = time.monotonic()

                await asyncio.sleep(self.cfg.vision.frame_interval_sec)

        finally:
            self.runtime.running = False
            if self._driver is not None:
                await asyncio.to_thread(self._driver.quit)
            self.log.info("Bot shutdown complete.")


def _install_sigint(bot: TikTokVisionBot) -> None:
    loop = asyncio.get_running_loop()

    def _handler(*_: Any) -> None:
        bot.request_stop()

    try:
        loop.add_signal_handler(signal.SIGINT, _handler)
        loop.add_signal_handler(signal.SIGTERM, _handler)
    except NotImplementedError:
        # Windows event loop may not support signal handlers the same way.
        signal.signal(signal.SIGINT, lambda *_: bot.request_stop())


async def _amain() -> None:
    cfg = DEFAULT_CONFIG
    runtime = BotRuntimeState()
    bot = TikTokVisionBot(cfg, runtime)

    dashboard_thread = None
    if cfg.enable_dashboard:
        from dashboard import run_dashboard_thread

        dashboard_thread = run_dashboard_thread(bot, runtime)

    _install_sigint(bot)
    try:
        await bot.run()
    finally:
        bot.request_stop()
        if dashboard_thread is not None:
            dashboard_thread.join(timeout=2.0)


def main() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
