"""
Human-like vertical swipes and taps using Selenium W3C pointer actions (Appium 2+).
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Tuple

from appium.webdriver.webdriver import WebDriver
from selenium.webdriver.common.actions import interaction
from selenium.webdriver.common.actions.action_builder import ActionBuilder
from selenium.webdriver.common.actions.pointer_input import PointerInput


@dataclass
class ScreenGeometry:
    width: int
    height: int


class GestureController:
    """Randomized taps and swipes to reduce rigid automation patterns."""

    def __init__(self, driver: WebDriver, swipe_cfg, tap_offset_px_max: int) -> None:
        self.driver = driver
        self.swipe_cfg = swipe_cfg
        self.tap_offset_px_max = tap_offset_px_max

    def _geom(self) -> ScreenGeometry:
        size = self.driver.get_window_size()
        return ScreenGeometry(width=int(size["width"]), height=int(size["height"]))

    def _pointer(self) -> PointerInput:
        return PointerInput(interaction.POINTER_TOUCH, "touch")

    def tap_xy(self, x: float, y: float) -> None:
        ox = random.randint(-self.tap_offset_px_max, self.tap_offset_px_max)
        oy = random.randint(-self.tap_offset_px_max, self.tap_offset_px_max)
        xi, yi = int(x + ox), int(y + oy)
        finger = self._pointer()
        actions = ActionBuilder(self.driver, mouse=finger)
        actions.pointer_action.move_to_location(xi, yi)
        actions.pointer_action.pointer_down()
        actions.pointer_action.pause(random.uniform(0.04, 0.12))
        actions.pointer_action.pointer_up()
        actions.perform()

    def tap_box_center(self, xyxy: Tuple[float, float, float, float]) -> None:
        x0, y0, x1, y1 = xyxy
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        self.tap_xy(cx, cy)

    def swipe_next_video(self) -> None:
        """
        Vertical swipe to advance FYP (finger moves upward on screen).
        """
        g = self._geom()
        frac0 = random.uniform(self.swipe_cfg.swipe_fraction_min, self.swipe_cfg.swipe_fraction_max)
        frac1 = random.uniform(1.0 - self.swipe_cfg.swipe_fraction_max, 1.0 - self.swipe_cfg.swipe_fraction_min)
        x = g.width * random.uniform(0.35, 0.65)
        y0 = g.height * frac0
        y1 = g.height * frac1
        if y1 >= y0:
            y0, y1 = y1, y0
        x0i = int(x + random.randint(-15, 15))
        y0i = int(y0 + random.randint(-20, 20))
        x1i = int(x + random.randint(-25, 25))
        y1i = int(y1 + random.randint(-20, 20))
        duration_ms = random.randint(self.swipe_cfg.swipe_speed_min_ms, self.swipe_cfg.swipe_speed_max_ms)
        pause_step = max(0.01, duration_ms / 1000.0 / 6.0)

        finger = self._pointer()
        actions = ActionBuilder(self.driver, mouse=finger)
        actions.pointer_action.move_to_location(x0i, y0i)
        actions.pointer_action.pointer_down()
        # Spread movement across small pauses for more natural velocity variation.
        steps = 5
        for s in range(1, steps + 1):
            t = s / steps
            xi = int(x0i + (x1i - x0i) * t + random.randint(-2, 2))
            yi = int(y0i + (y1i - y0i) * t + random.randint(-2, 2))
            actions.pointer_action.move_to_location(xi, yi)
            actions.pointer_action.pause(pause_step * random.uniform(0.85, 1.15))
        actions.pointer_action.release()
        actions.perform()

    async def tap_xy_async(self, x: float, y: float) -> None:
        await asyncio.to_thread(self.tap_xy, x, y)

    async def tap_box_center_async(self, xyxy: Tuple[float, float, float, float]) -> None:
        await asyncio.to_thread(self.tap_box_center, xyxy)

    async def swipe_next_video_async(self) -> None:
        await asyncio.to_thread(self.swipe_next_video)
