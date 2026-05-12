"""
Pacing, daily caps, cooldowns, and lightweight error recovery helpers.

These controls reduce mechanical repetition and help avoid hammering the UI.
They do not guarantee compliance with any platform policy; use responsibly.
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional


@dataclass
class DailyStats:
    day: str
    follows: int


class DailyFollowLimiter:
    """Persists follow counts per UTC day on disk."""

    def __init__(self, state_path: Path, max_per_day: int) -> None:
        self.state_path = state_path
        self.max_per_day = max_per_day
        self._stats = self._load()

    def _load(self) -> DailyStats:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return DailyStats(day=str(raw.get("day", "")), follows=int(raw.get("follows", 0)))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        today = date.today().isoformat()
        return DailyStats(day=today, follows=0)

    def _persist(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"day": self._stats.day, "follows": self._stats.follows}
        self.state_path.write_text(json.dumps(payload), encoding="utf-8")

    def _rollover_if_needed(self) -> None:
        today = date.today().isoformat()
        if self._stats.day != today:
            self._stats = DailyStats(day=today, follows=0)
            self._persist()

    def can_follow(self) -> bool:
        self._rollover_if_needed()
        return self._stats.follows < self.max_per_day

    def register_follow(self) -> None:
        self._rollover_if_needed()
        self._stats.follows += 1
        self._persist()

    @property
    def follows_today(self) -> int:
        self._rollover_if_needed()
        return self._stats.follows


class CooldownController:
    """Escalating backoff after repeated failures."""

    def __init__(self, error_threshold: int, min_sec: float, max_sec: float) -> None:
        self.error_threshold = max(1, error_threshold)
        self.min_sec = min_sec
        self.max_sec = max_sec
        self._errors = 0

    def reset(self) -> None:
        self._errors = 0

    def register_error(self) -> None:
        self._errors += 1

    def register_success(self) -> None:
        self._errors = max(0, self._errors - 1)

    async def maybe_cooldown(self) -> None:
        if self._errors < self.error_threshold:
            return
        duration = random.uniform(self.min_sec, self.max_sec)
        await asyncio.sleep(duration)
        self._errors = 0


async def human_delay(min_sec: float, max_sec: float) -> None:
    await asyncio.sleep(random.uniform(min_sec, max_sec))


async def occasional_pause(probability: float, min_sec: float, max_sec: float) -> None:
    if random.random() < probability:
        await asyncio.sleep(random.uniform(min_sec, max_sec))
