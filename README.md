# TikTok AI Vision Bot (Android + Appium)

> **Disclaimer:** Automated interaction with TikTok may violate the TikTok Terms of Service and local laws. This repository is intended for **educational and authorized testing** (for example, devices and accounts you own). You are responsible for how you use it.

## Features

- **Live capture:** ADB `screencap` (default) or Appium screenshots, processed every configurable interval.
- **Vision:** YOLOv8 UI detection + pytesseract OCR fallback for Follow / Following and safety keywords.
- **Gestures:** Human-like taps (jitter) and vertical swipes via Selenium W3C pointer actions.
- **Safety:** Immediate halt on captcha / login / verification style text, with screenshot + `logs/SAFETY_HALT.txt`.
- **Limits:** Daily follow cap, random delays, cooldown after errors, optional Tk dashboard.

## Requirements

- **Python 3.11+**
- **Android device** with USB debugging (non-root is fine).
- **ADB** on your PATH (Platform Tools).
- **Tesseract OCR** installed and on PATH ([Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)).
- **Appium 2** server with **UiAutomator2** driver, reachable at `http://127.0.0.1:4723` by default.
- **Trained YOLO weights** at `models/tiktok_ui.pt` (train your own — see **YOLO training** below). Without weights, the bot still runs using **OCR-only** follow detection in the bottom ROI (less reliable).

## Installation

```powershell
cd tiktok_ai_bot
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### ADB quick setup (Windows)

1. Install [Google Platform Tools](https://developer.android.com/tools/releases/platform-tools).
2. Enable **Developer options** → **USB debugging** on the phone.
3. Plug in USB, accept the RSA fingerprint.
4. Verify:

```powershell
adb devices
```

Set a specific device serial (optional):

```powershell
$env:ANDROID_SERIAL="YOUR_SERIAL_HERE"
```

### Appium quick setup

1. Install Node LTS, then:

```powershell
npm i -g appium
appium driver install uiautomator2
```

2. Start the server (default port **4723**):

```powershell
appium
```

3. Match TikTok’s **package / activity** to your APK region. Defaults in `config.py` target the common international package `com.zhiliaoapp.musically`. Override with environment variables if needed:

```powershell
$env:TIKTOK_PACKAGE="com.zhiliaoapp.musically"
$env:TIKTOK_ACTIVITY="com.ss.android.ugc.aweme.splash.SplashActivity"
```

Use `adb shell cmd package resolve-activity --brief com.zhiliaoapp.musically | findstr com.` to discover a working activity on your build.

## Running the bot

From `tiktok_ai_bot`:

```powershell
python main.py
```

Optional desktop dashboard (Tkinter):

```powershell
$env:BOT_DASHBOARD="1"
python main.py
```

### Useful environment variables

| Variable | Purpose |
|----------|---------|
| `APPIUM_SERVER_URL` | Appium base URL (default `http://127.0.0.1:4723`) |
| `ANDROID_SERIAL` | ADB / Appium device UDID |
| `BOT_CAPTURE_METHOD` | `adb` (default) or `appium` |
| `BOT_YOLO_WEIGHTS` | Path to custom `.pt` weights |
| `BOT_MAX_FOLLOWS_DAY` | Daily follow cap |
| `BOT_FRAME_INTERVAL` | Seconds between loop iterations (after work) |
| `BOT_OCR_CONFIDENCE` | Minimum OCR confidence (0–100 scale from Tesseract) |
| `BOT_KEYWORD_ALLOWLIST` | Comma-separated keywords — video OCR must match one to allow follow |
| `BOT_USERNAME_BLOCKLIST` | Comma-separated substrings for usernames to skip |
| `BOT_WHITELIST_MODE` | `1` to only follow when allowlist matches username heuristics |

## YOLO training

1. Capture screenshots from your device at the **same resolution** you will automate.
2. Label bounding boxes in **YOLO txt** format (`class cx cy w h` normalized).
3. Folder layout:

```text
dataset/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```

4. Copy `training/dataset.example.yaml` → `training/dataset.yaml` and fix `path:`.
5. Train:

```powershell
python training/train_yolo.py --data training/dataset.yaml --model n --epochs 100 --device 0
```

Class indices **must** follow `detector.YOLO_CLASS_NAMES`. The training script copies `best.pt` to `models/tiktok_ui.pt` when complete.

### Annotation tips

- Include diverse FYP states: ads, LIVE, sponsored badges, dark/light theme, different locales.
- Keep **Follow** vs **Following** visually distinct labels.
- Export **PNG/JPEG** without aggressive compression artifacts.

## Debugging

- **Blank detections:** Confirm `models/tiktok_ui.pt` exists and class names match training. Lower `BOT_YOLO_CONF`.
- **Wrong taps:** Re-train with more samples at your target resolution; verify Appium coordinates match ADB capture resolution (should, if same orientation).
- **OCR misses:** Install correct Tesseract language packs; tune `BOT_OCR_CONFIDENCE` and `follow_roi_rel` in `config.py`.
- **Session drops:** Increase `new_command_timeout` in `AppiumConfig`; keep USB stable; watch `logs/bot.log`.

## Project layout

```text
tiktok_ai_bot/
  main.py
  detector.py
  vision.py
  swipe.py
  follow.py
  anti_detection.py
  config.py
  logger.py
  dashboard.py
  screenshots/
  logs/
  models/
  training/
```

Logs: `logs/bot.log` (rotating), `logs/follows.csv`, `logs/daily_follow_state.json`.

## Async & performance notes

- Blocking work (ADB, Appium, YOLO, Tesseract) is wrapped in `asyncio.to_thread` to keep the event loop responsive.
- Avoid retaining full-resolution frame history; the loop keeps only the latest frame plus optional JPEG preview bytes for the dashboard.
