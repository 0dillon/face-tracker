"""Focus Guard: Real-time anti-distraction webcam monitor with popup video alerts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

from alert_player import AlertPlayer, get_screen_size
from focus_tracker import FocusMetrics, FocusTracker, TrackerConfig
from hud import SessionStats, draw_tactical_hud
from phone_detector import PhoneDetectionResult, PhoneDetector


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT_DIR / "models" / "face_landmarker.task"
DEFAULT_PHONE_MODEL = ROOT_DIR / "models" / "yolo11s.pt"
DEFAULT_ALERTS_DIR = ROOT_DIR / "alerts"
MAIN_WINDOW_NAME = "Focus Guard - Webcam"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time webcam focus monitor that pops up a video alert when you get distracted."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--alert",
        type=Path,
        default=None,
        help="Path to a specific alert video (.mp4/.mov/etc.). Defaults to any video in alerts/.",
    )
    parser.add_argument(
        "--grace",
        type=float,
        default=0.45,
        help="Seconds of distraction before popup triggers (default: 0.45)",
    )
    parser.add_argument(
        "--pitch-down",
        type=float,
        default=12.0,
        help="Head pitch-down threshold in degrees (default: 12.0)",
    )
    parser.add_argument(
        "--yaw",
        type=float,
        default=22.0,
        help="Head turn left/right threshold in degrees (default: 22.0)",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=0.85,
        help="Alert audio volume from 0.0 to 1.0 (default: 0.85)",
    )
    parser.add_argument(
        "--phone-conf",
        type=float,
        default=0.70,
        help="Confidence threshold to acquire a cell phone (default: 0.70)",
    )
    parser.add_argument("--no-phone", action="store_true", help="Disable cell phone detection")
    parser.add_argument("--mute", action="store_true", help="Start with audio muted")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config = TrackerConfig(
        pitch_down_threshold=args.pitch_down,
        yaw_away_threshold=args.yaw,
    )

    try:
        tracker = FocusTracker(DEFAULT_MODEL, config=config)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    phone_detector: PhoneDetector | None = None
    phone_enabled = not args.no_phone
    if phone_enabled:
        try:
            phone_detector = PhoneDetector(DEFAULT_PHONE_MODEL, score_threshold=args.phone_conf)
        except FileNotFoundError as exc:
            print(f"Warning: {exc} Continuing without phone detection.", file=sys.stderr)
            phone_enabled = False

    alert_player = AlertPlayer(
        alerts_dir=DEFAULT_ALERTS_DIR,
        specific_video=args.alert,
        volume=args.volume,
        muted=args.mute,
    )

    if alert_player.has_videos:
        names = ", ".join(v.name for v in alert_player.videos)
        print(f"Loaded alert video(s): {names}")
    else:
        print("No alert videos found in alerts/ — using built-in animated popup + alarm beep.")
        print(f"Tip: Drop any .mp4 file into {DEFAULT_ALERTS_DIR} to use your own meme/clip!")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open webcam index {args.camera}.", file=sys.stderr)
        tracker.close()
        if phone_detector is not None:
            phone_detector.close()
        alert_player.close()
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    screen_w, screen_h = get_screen_size()
    cam_win_w = int(screen_w * 0.62)           # ~1190px wide on 1080p — big & clean for filming
    cam_win_h = int(cam_win_w * 9 / 16)        # ~670px tall (16:9)
    cam_win_x = max(20, screen_w - cam_win_w - 40)
    cam_win_y = max(40, (screen_h - cam_win_h) // 2)

    cv2.namedWindow(MAIN_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN_WINDOW_NAME, cam_win_w, cam_win_h)
    cv2.moveWindow(MAIN_WINDOW_NAME, cam_win_x, cam_win_y)

    paused = False
    show_landmarks = True
    distracted_since: float | None = None
    focused_since: float | None = None
    recovery_debounce = 0.15

    stats = SessionStats()
    prev_time = time.perf_counter()
    fps = 30.0
    metrics = FocusMetrics()
    phone_result = PhoneDetectionResult()

    print("Running Focus Guard. Look normally at your screen and press [C] to calibrate. Press [Q] to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            dt = min(max(now - prev_time, 1e-4), 0.25)
            prev_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

            if not paused:
                timestamp_ms = int(now * 1000)
                metrics = tracker.process(frame, timestamp_ms)

                if phone_enabled and phone_detector is not None:
                    phone_result = phone_detector.process(frame, timestamp_ms)
                    if phone_result.detected:
                        metrics.distracted = True
                        metrics.reason = "PHONE IN HAND"
                else:
                    phone_result = PhoneDetectionResult()

                if metrics.face_detected or phone_result.detected:
                    if metrics.distracted:
                        stats.distracted_seconds += dt
                        stats.current_streak = 0.0
                    else:
                        stats.focused_seconds += dt
                        stats.current_streak += dt
                        if stats.current_streak > stats.best_streak:
                            stats.best_streak = stats.current_streak

                if metrics.distracted:
                    focused_since = None
                    if distracted_since is None:
                        distracted_since = now
                    distracted_for = now - distracted_since
                    if distracted_for >= args.grace:
                        if not alert_player.active:
                            stats.alert_count += 1
                        alert_player.start()
                else:
                    distracted_since = None
                    distracted_for = 0.0
                    if alert_player.active:
                        if focused_since is None:
                            focused_since = now
                        if (now - focused_since) >= recovery_debounce:
                            alert_player.stop()
            else:
                distracted_since = None
                distracted_for = 0.0
                if alert_player.active:
                    alert_player.stop()

            if alert_player.active:
                alert_player.update(reason=metrics.reason)

            draw_tactical_hud(
                frame=frame,
                metrics=metrics,
                config=config,
                stats=stats,
                calibrated=tracker.baseline.calibrated,
                paused=paused,
                muted=alert_player.muted,
                show_landmarks=show_landmarks,
                alert_active=alert_player.active,
                distracted_for=distracted_for,
                grace_seconds=args.grace,
                fps=fps,
                phone_result=phone_result,
                phone_enabled=phone_enabled,
            )

            cv2.imshow(MAIN_WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == ord("c"):
                if tracker.calibrate_current():
                    print(
                        f"Calibrated baseline -> pitch={tracker.baseline.pitch:+.1f} deg, "
                        f"yaw={tracker.baseline.yaw:+.1f} deg"
                    )
            elif key == ord("r"):
                tracker.reset_calibration()
                print("Calibration reset.")
            elif key == ord("d"):
                show_landmarks = not show_landmarks
            elif key == ord("t"):
                if phone_detector is not None:
                    phone_enabled = not phone_enabled
                    print(f"Phone detection: {'ON' if phone_enabled else 'OFF'}")
            elif key == ord("p"):
                paused = not paused
                if paused:
                    alert_player.stop()
            elif key == ord("m"):
                alert_player.muted = not alert_player.muted
                if alert_player.muted and alert_player.active:
                    alert_player.stop()
    finally:
        cap.release()
        alert_player.close()
        tracker.close()
        if phone_detector is not None:
            phone_detector.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
