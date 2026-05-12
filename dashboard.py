"""
Optional Tkinter dashboard: start/stop hook, counters, and a lightweight preview.

Run with ``BOT_DASHBOARD=1`` or ``BotConfig.enable_dashboard = True``.
"""

from __future__ import annotations

import io
import threading
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from main import BotRuntimeState, TikTokVisionBot


def run_dashboard_thread(bot: "TikTokVisionBot", runtime: "BotRuntimeState") -> threading.Thread:
    th = threading.Thread(target=_dashboard_main, args=(bot, runtime), daemon=True)
    th.start()
    return th


def _dashboard_main(bot: "TikTokVisionBot", runtime: "BotRuntimeState") -> None:
    root = tk.Tk()
    root.title("TikTok AI Bot — Dashboard")
    root.geometry("420x360")

    status = ttk.Label(root, text="Status: starting…")
    status.pack(anchor="w", padx=10, pady=6)

    follows = ttk.Label(root, text="Follows (session): 0")
    follows.pack(anchor="w", padx=10, pady=2)

    swipes = ttk.Label(root, text="Swipes: 0")
    swipes.pack(anchor="w", padx=10, pady=2)

    decision = ttk.Label(root, text="Last decision: —")
    decision.pack(anchor="w", padx=10, pady=2)

    preview = ttk.Label(root)
    preview.pack(padx=10, pady=10)

    def on_stop() -> None:
        bot.request_stop()
        status.config(text="Status: stop requested")

    stop_btn = ttk.Button(root, text="Stop bot", command=on_stop)
    stop_btn.pack(pady=6)

    hint = ttk.Label(
        root,
        text="Live preview updates from resized JPEG frames while the bot loop runs.",
        wraplength=380,
        justify="left",
    )
    hint.pack(padx=10, pady=6)

    def tick() -> None:
        follows.config(text=f"Follows (session): {bot.log.follow_count}")
        swipes.config(text=f"Swipes: {runtime.total_swipes}")
        decision.config(text=f"Last decision: {runtime.last_decision}")
        status.config(text="Status: running" if runtime.running else "Status: idle / stopped")
        if runtime.last_preview_jpeg:
            try:
                from PIL import Image, ImageTk

                im = Image.open(io.BytesIO(runtime.last_preview_jpeg))
                im.thumbnail((320, 560))
                photo = ImageTk.PhotoImage(im)
                preview.configure(image=photo)
                preview.image = photo  # noqa: SLF001 - keep ref
            except Exception:
                pass
        root.after(400, tick)

    tick()
    root.mainloop()
