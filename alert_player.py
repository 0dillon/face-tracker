"""Popup video + audio alert player with auto-cached fast 30fps playback."""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import time
from typing import Optional

import cv2
import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
POPUP_WINDOW_NAME = "BACK TO WORK!"


def get_screen_size() -> tuple[int, int]:
    """Return primary display (width, height) in pixels."""
    try:
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        w = int(user32.GetSystemMetrics(0))
        h = int(user32.GetSystemMetrics(1))
        if w > 300 and h > 300:
            return w, h
    except Exception:
        pass
    return 1920, 1080


def _build_fallback_beep_sound(freq_hz: float = 880.0, duration_s: float = 0.25) -> Optional["pygame.mixer.Sound"]:
    """Generate a short attention-grabbing two-tone beep in memory for pygame."""
    if not PYGAME_AVAILABLE or not pygame.mixer.get_init():
        return None

    sample_rate = 44100
    n_samples = int(sample_rate * duration_s)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False)

    wave = 0.55 * np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)
    envelope = np.ones_like(t)
    fade = min(int(sample_rate * 0.02), n_samples // 4)
    envelope[:fade] = np.linspace(0.0, 1.0, fade)
    envelope[-fade:] = np.linspace(1.0, 0.0, fade)

    audio = np.int16(wave * envelope * 22000)
    stereo = np.column_stack((audio, audio))
    return pygame.sndarray.make_sound(stereo)


def _file_cache_key(video_path: Path, suffix: str = "") -> str:
    stat = video_path.stat()
    raw = f"{video_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{suffix}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _extract_audio_wav(video_path: Path, cache_dir: Path) -> Optional[Path]:
    """Extract audio track from a video file into a cached .wav using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _file_cache_key(video_path, "wav")
    wav_path = cache_dir / f"{video_path.stem}_{key}.wav"
    if wav_path.exists() and wav_path.stat().st_size > 0:
        return wav_path

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(wav_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25,
            check=False,
        )
        if res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 0:
            return wav_path
    except Exception:
        pass
    return None


def _prepare_fast_video(
    video_path: Path,
    cache_dir: Path,
    max_width: int,
    max_height: int,
    target_fps: int = 30,
) -> Path:
    """Pre-scale high-res/60fps videos to exact display size @ 30fps for zero-lag playback."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return video_path

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    if src_w <= 0 or src_h <= 0:
        return video_path

    scale = min(max_width / src_w, max_height / src_h)
    # Keep even dimensions required by H.264
    dst_w = max(2, int(round(src_w * scale)) // 2 * 2)
    dst_h = max(2, int(round(src_h * scale)) // 2 * 2)

    # Already lightweight? Use directly
    if src_w <= max_width + 20 and src_h <= max_height + 20 and src_fps <= target_fps + 2:
        return video_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _file_cache_key(video_path, f"{dst_w}x{dst_h}@{target_fps}")
    cached_mp4 = cache_dir / f"{video_path.stem}_{key}.mp4"
    if cached_mp4.exists() and cached_mp4.stat().st_size > 0:
        return cached_mp4

    print(f"Optimizing alert video for smooth playback ({src_w}x{src_h} @ {src_fps:.0f}fps -> {dst_w}x{dst_h} @ {target_fps}fps): {video_path.name}")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-an",
        "-vf",
        f"scale={dst_w}:{dst_h}:flags=lanczos,fps={target_fps}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "fastdecode",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(cached_mp4),
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        if res.returncode == 0 and cached_mp4.exists() and cached_mp4.stat().st_size > 0:
            return cached_mp4
    except Exception:
        pass
    return video_path


class AlertPlayer:
    """Manages the distraction popup window (video or animated fallback) and synced audio."""

    def __init__(
        self,
        alerts_dir: Path,
        specific_video: Optional[Path] = None,
        volume: float = 0.85,
        muted: bool = False,
        max_width: Optional[int] = None,
        max_height: Optional[int] = None,
        window_pos: Optional[tuple[int, int]] = None,
    ) -> None:
        self.alerts_dir = Path(alerts_dir)
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self.muted = muted

        screen_w, screen_h = get_screen_size()
        self.max_width = max_width or int(screen_w * 0.36)    # ~690px on 1080p
        self.max_height = max_height or int(screen_h * 0.78)  # ~840px on 1080p
        self.window_pos = window_pos or (50, max(40, (screen_h - self.max_height) // 2))

        self.active = False
        self._window_open = False
        self._window_size: tuple[int, int] = (self.max_width, int(self.max_width * 0.6))
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 30.0
        self._start_time: float = 0.0
        self._last_frame_idx: int = -1
        self._current_frame: Optional[np.ndarray] = None
        self._current_video: Optional[Path] = None

        self._audio_ready = False
        self._fallback_sound: Optional["pygame.mixer.Sound"] = None
        self._last_fallback_beep: float = 0.0
        self._sound_cache: dict[Path, Optional[Path]] = {}
        self._video_cache: dict[Path, Path] = {}

        if PYGAME_AVAILABLE and not self.muted:
            try:
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
                self._audio_ready = True
                self._fallback_sound = _build_fallback_beep_sound()
                if self._fallback_sound is not None:
                    self._fallback_sound.set_volume(self.volume)
            except Exception:
                self._audio_ready = False

        # Discover alert videos
        self.videos: list[Path] = []
        if specific_video is not None:
            p = Path(specific_video)
            if p.exists():
                self.videos = [p]
        else:
            if self.alerts_dir.exists():
                self.videos = sorted(
                    p for p in self.alerts_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
                )

        # Pre-extract audio and pre-scale heavy videos once so popups are instant & lag-free
        audio_cache_dir = self.alerts_dir / ".audio_cache"
        video_cache_dir = self.alerts_dir / ".video_cache"
        for vid in self.videos:
            self._sound_cache[vid] = _extract_audio_wav(vid, audio_cache_dir)
            self._video_cache[vid] = _prepare_fast_video(
                vid,
                video_cache_dir,
                max_width=self.max_width,
                max_height=self.max_height,
                target_fps=30,
            )

    @property
    def has_videos(self) -> bool:
        return len(self.videos) > 0

    def start(self) -> None:
        """Start showing the popup alert and playing audio."""
        if self.active:
            return

        self.active = True
        self._start_time = time.perf_counter()
        self._last_frame_idx = -1
        self._current_frame = None
        self._last_fallback_beep = 0.0

        if self.videos:
            self._current_video = random.choice(self.videos)
            play_path = self._video_cache.get(self._current_video, self._current_video)
            self._cap = cv2.VideoCapture(str(play_path))
            fps = self._cap.get(cv2.CAP_PROP_FPS)
            self._fps = fps if fps and 1.0 < fps < 120.0 else 30.0
            vw = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vh = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if vw > 0 and vh > 0:
                scale = min(self.max_width / vw, self.max_height / vh, 1.0)
                self._window_size = (max(200, int(vw * scale)), max(200, int(vh * scale)))

            wav_path = self._sound_cache.get(self._current_video)
            if self._audio_ready and not self.muted and wav_path and wav_path.exists():
                try:
                    pygame.mixer.music.load(str(wav_path))
                    pygame.mixer.music.set_volume(self.volume)
                    pygame.mixer.music.play(loops=-1)
                except Exception:
                    pass
        else:
            self._current_video = None
            self._cap = None
            self._window_size = (560, 325)

    def stop(self) -> None:
        """Stop audio playback and close the popup window immediately."""
        if not self.active and not self._window_open:
            return

        self.active = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._current_frame = None

        if self._audio_ready:
            try:
                pygame.mixer.music.stop()
                if self._fallback_sound is not None:
                    self._fallback_sound.stop()
            except Exception:
                pass

        if self._window_open:
            try:
                cv2.destroyWindow(POPUP_WINDOW_NAME)
            except cv2.error:
                pass
            self._window_open = False

    def _ensure_window(self) -> None:
        if not self._window_open:
            cv2.namedWindow(POPUP_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(POPUP_WINDOW_NAME, self._window_size[0], self._window_size[1])
            cv2.moveWindow(POPUP_WINDOW_NAME, self.window_pos[0], self.window_pos[1])
            try:
                cv2.setWindowProperty(POPUP_WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
            except cv2.error:
                pass
            self._window_open = True

    def _render_fallback_frame(self, elapsed: float, reason: str) -> np.ndarray:
        """Render a clean minimal alert frame when no .mp4 is in alerts/."""
        w, h = self._window_size
        flash = int(elapsed * 3.0) % 2 == 0
        bg = (24, 24, 28) if flash else (35, 22, 165)
        canvas = np.full((h, w, 3), bg, dtype=np.uint8)

        title = "BACK TO WORK!"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.25, 3)
        cv2.putText(
            canvas,
            title,
            (max(20, (w - tw) // 2), int(h * 0.48)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.25,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

        hint = "Drop any .mp4 into alerts/ to customize"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.putText(
            canvas,
            hint,
            (max(20, (w - hw) // 2), int(h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (210, 215, 220),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def update(self, reason: str = "DISTRACTED") -> None:
        """Advance video frame / fallback animation. Call once per main loop tick."""
        if not self.active:
            return

        now = time.perf_counter()
        elapsed = now - self._start_time
        self._ensure_window()

        if self._cap is not None and self._cap.isOpened():
            target_idx = int(elapsed * self._fps)
            if target_idx > self._last_frame_idx or self._current_frame is None:
                steps = max(1, min(target_idx - self._last_frame_idx, 3))
                frame = None
                for _ in range(steps):
                    ok, f = self._cap.read()
                    if not ok:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._start_time = now
                        self._last_frame_idx = -1
                        ok, f = self._cap.read()
                    if ok:
                        frame = f
                self._last_frame_idx = target_idx
                if frame is not None:
                    h, w = frame.shape[:2]
                    if w > self.max_width or h > self.max_height:
                        scale = min(self.max_width / w, self.max_height / h)
                        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
                    self._current_frame = frame

            if self._current_frame is not None:
                cv2.imshow(POPUP_WINDOW_NAME, self._current_frame)
        else:
            frame = self._render_fallback_frame(elapsed, reason)
            cv2.imshow(POPUP_WINDOW_NAME, frame)
            if (
                self._audio_ready
                and not self.muted
                and self._fallback_sound is not None
                and (now - self._last_fallback_beep) >= 0.75
            ):
                self._fallback_sound.play()
                self._last_fallback_beep = now

    def close(self) -> None:
        self.stop()
        if self._audio_ready:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self._audio_ready = False
