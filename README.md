# Focus Guard (Face, Gaze & Phone Distraction Tracker)

Real-time webcam focus monitor built with **Python + OpenCV + MediaPipe Face Landmarker + YOLO11s**.  
Whenever you look down, turn away from your screen, or pick up your phone, an always-on-top popup video with synced audio jumps onto your screen—and closes the instant you lock back in!

## Features
- **3D Head Pose & Eye Gaze Tracking**: MediaPipe Face Landmarker tracks pitch, yaw, iris gaze, and eye-down blendshapes with one-key neutral calibration.
- **Real-Time Phone-in-Hand Detection**: Async **YOLO11s** (`>= 70%` acquire confidence) fused with a fast **OpenCV KCF** visual tracker so the phone box stays continuously locked without lagging the webcam.
- **Zero-Lag Popup Video + Audio Alerts**: Drop any `.mp4`/`.mov`/`.mkv`/`.webm` clips into `alerts/` (auto-scaled to 30 FPS & cached via `ffmpeg` with synced `pygame` audio, plus a built-in fallback alert if `alerts/` is empty).
- **Minimal Tactical HUD**: Faint 3D triangulated face mesh, eye outlines, corner attitude ball, and phone target brackets.

## Quick Start

1. **Create a virtual environment & install dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Requires `ffmpeg` on PATH for alert video audio extraction & fast-playback caching.)*

2. **(Optional) Add custom alert clips**  
   Drop any `.mp4` clip(s) into the `alerts/` folder.

3. **Run**
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
   *(On first run, `models/yolo11s.pt` downloads automatically.)*

4. **Calibrate**  
   Look normally at your screen and press **`C`** to set your personal baseline.

## Controls

| Key | Action |
|-----|--------|
| `C` | Calibrate neutral head & gaze baseline |
| `R` | Reset calibration |
| `D` | Toggle face mesh & eye overlay |
| `T` | Toggle phone-in-hand detection |
| `M` | Mute / unmute alert audio |
| `P` | Pause / resume detection |
| `Q` / `Esc` | Quit |

## Useful CLI Options

```powershell
# Use a specific video clip and shorter trigger delay
.\.venv\Scripts\python.exe main.py --alert alerts\clip.mp4 --grace 0.35

# Adjust head/phone sensitivity
.\.venv\Scripts\python.exe main.py --pitch-down 12 --yaw 22 --phone-conf 0.70

# Disable phone detection or pick a different camera
.\.venv\Scripts\python.exe main.py --no-phone --camera 1
```
