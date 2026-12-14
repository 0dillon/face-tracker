"""Real-time cell phone detector (YOLO11s 480px) + lightweight KCF visual tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO


COCO_CELL_PHONE_CLASS = 67


@dataclass
class PhoneBox:
    x: int
    y: int
    w: int
    h: int
    score: float


@dataclass
class PhoneDetectionResult:
    detected: bool = False
    boxes: list[PhoneBox] = field(default_factory=list)
    max_score: float = 0.0
    tracking_mode: str = "IDLE"  # "LOCKED" (fresh YOLO det), "TRACKING" (KCF), or "IDLE"


def _iou(a: PhoneBox, b: PhoneBox) -> float:
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / max(union, 1)


def _center_dist_norm(a: PhoneBox, b: PhoneBox) -> float:
    acx, acy = a.x + a.w * 0.5, a.y + a.h * 0.5
    bcx, bcy = b.x + b.w * 0.5, b.y + b.h * 0.5
    diag = max(1.0, float(np.hypot(max(a.w, b.w), max(a.h, b.h))))
    return float(np.hypot(acx - bcx, acy - bcy)) / diag


class PhoneDetector:
    """Hybrid YOLO11s (480px, CPU-throttled) + fast KCF tracker for lag-free phone lock.

    - Limits PyTorch to 2 CPU threads and runs YOLO at ~3 Hz in a background thread so
      webcam & popup video playback stay silky smooth.
    - Uses hysteresis: requires `score_threshold` (default 0.70) to acquire a phone,
      then maintains lock down to `maintain_threshold` (default 0.40).
    - Between YOLO passes, lightweight OpenCV KCF tracks the phone smoothly (<1 ms/frame).
    """

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.70,
        maintain_threshold: float = 0.40,
        max_unconfirmed_seconds: float = 1.6,
        detect_interval: float = 0.30,
        tracker_scale: float = 0.40,
        imgsz: int = 480,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        self.acquire_threshold = float(score_threshold)
        self.maintain_threshold = float(min(maintain_threshold, score_threshold))
        self.max_unconfirmed_seconds = max_unconfirmed_seconds
        self.detect_interval = detect_interval
        self.tracker_scale = tracker_scale
        self.imgsz = imgsz

        # Prevent PyTorch from saturating all CPU cores and starving OpenCV/MediaPipe
        try:
            torch.set_num_threads(2)
        except Exception:
            pass

        self._model = YOLO(str(self.model_path))

        # Visual tracker state (owned by main thread)
        self._tracker: Optional[cv2.Tracker] = None
        self._tracked_box: Optional[PhoneBox] = None
        self._last_confirmed_time: float = 0.0
        self._last_reinit_time: float = 0.0
        self._last_submit_time: float = 0.0

        # Background detection worker state
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame_event = threading.Event()
        self._pending_frame: Optional[np.ndarray] = None
        self._latest_detections: Optional[list[PhoneBox]] = None
        self._latest_det_seq: int = 0
        self._consumed_det_seq: int = 0

        self._worker = threading.Thread(target=self._detect_loop, daemon=True)
        self._worker.start()

    def _detect_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_event.wait(timeout=0.05):
                continue
            self._frame_event.clear()

            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                continue

            try:
                results = self._model.predict(
                    source=frame,
                    imgsz=self.imgsz,
                    conf=self.maintain_threshold,
                    classes=[COCO_CELL_PHONE_CLASS],
                    verbose=False,
                )

                boxes: list[PhoneBox] = []
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    xyxy = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    for (x1, y1, x2, y2), conf in zip(xyxy, confs):
                        w = int(x2 - x1)
                        h = int(y2 - y1)
                        if w < 16 or h < 16:
                            continue
                        boxes.append(
                            PhoneBox(
                                x=int(x1),
                                y=int(y1),
                                w=w,
                                h=h,
                                score=float(conf),
                            )
                        )
                boxes.sort(key=lambda b: b.score, reverse=True)

                with self._lock:
                    self._latest_detections = boxes
                    self._latest_det_seq += 1
            except Exception:
                pass

    def _init_tracker(self, small_frame: np.ndarray, box: PhoneBox) -> None:
        s = self.tracker_scale
        sh, sw = small_frame.shape[:2]
        x = max(0, min(sw - 12, int(box.x * s)))
        y = max(0, min(sh - 12, int(box.y * s)))
        w = max(12, min(sw - x, int(box.w * s)))
        h = max(12, min(sh - y, int(box.h * s)))

        tracker = cv2.TrackerKCF_create()
        tracker.init(small_frame, (x, y, w, h))
        self._tracker = tracker
        self._tracked_box = PhoneBox(box.x, box.y, box.w, box.h, box.score)
        self._last_reinit_time = time.perf_counter()

    def _clear_tracker(self) -> None:
        self._tracker = None
        self._tracked_box = None

    def close(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int = 0) -> PhoneDetectionResult:
        """Update fast KCF tracker every frame and fuse with throttled YOLO11s passes."""
        now = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]

        # 1. Submit a frame to background YOLO at most every `detect_interval` seconds
        submit_frame = (now - self._last_submit_time) >= self.detect_interval
        with self._lock:
            if submit_frame and self._pending_frame is None:
                self._pending_frame = frame_bgr.copy()
                self._last_submit_time = now
                self._frame_event.set()

            new_det_available = self._latest_det_seq != self._consumed_det_seq
            detections = (
                list(self._latest_detections)
                if (new_det_available and self._latest_detections is not None)
                else None
            )
            if new_det_available:
                self._consumed_det_seq = self._latest_det_seq

        # Downscaled frame for ultra-fast KCF visual tracking (<1 ms/frame)
        small_frame: Optional[np.ndarray] = None
        if self._tracker is not None or (detections is not None and detections):
            s = self.tracker_scale
            small_w, small_h = max(64, int(fw * s)), max(64, int(fh * s))
            small_frame = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)

        # 2. Step visual tracker if currently locked on
        if self._tracker is not None and self._tracked_box is not None and small_frame is not None:
            ok, bbox = self._tracker.update(small_frame)
            if ok:
                s = self.tracker_scale
                bx, by, bw, bh = bbox
                x = int(bx / s)
                y = int(by / s)
                w = int(bw / s)
                h = int(bh / s)
                if w >= 18 and h >= 18 and x + w > 8 and y + h > 8 and x < fw - 8 and y < fh - 8:
                    x = max(0, min(fw - 1, x))
                    y = max(0, min(fh - 1, y))
                    w = min(fw - x, w)
                    h = min(fh - y, h)
                    prev = self._tracked_box
                    alpha = 0.65
                    self._tracked_box = PhoneBox(
                        x=int(alpha * x + (1 - alpha) * prev.x),
                        y=int(alpha * y + (1 - alpha) * prev.y),
                        w=int(alpha * w + (1 - alpha) * prev.w),
                        h=int(alpha * h + (1 - alpha) * prev.h),
                        score=prev.score,
                    )
            else:
                # KCF momentarily lost track; drop KCF tracker but keep box alive until next YOLO pass
                self._tracker = None

        # 3. Fuse fresh async YOLO results with tracker state (hysteresis)
        fresh_match = False
        if detections is not None and detections and small_frame is not None:
            if self._tracked_box is not None:
                best_match: Optional[PhoneBox] = None
                for det in detections:
                    if _iou(self._tracked_box, det) > 0.15 or _center_dist_norm(self._tracked_box, det) < 0.85:
                        best_match = det
                        break

                if best_match is not None:
                    self._last_confirmed_time = now
                    fresh_match = True
                    if self._tracker is None or (now - self._last_reinit_time) >= 0.35 or _iou(self._tracked_box, best_match) < 0.55:
                        self._init_tracker(small_frame, best_match)
                    else:
                        self._tracked_box.score = max(best_match.score, self._tracked_box.score * 0.92)
                elif detections[0].score >= self.acquire_threshold:
                    self._last_confirmed_time = now
                    fresh_match = True
                    self._init_tracker(small_frame, detections[0])
            else:
                if detections[0].score >= self.acquire_threshold:
                    self._last_confirmed_time = now
                    fresh_match = True
                    self._init_tracker(small_frame, detections[0])

        # 4. Drop lock if YOLO hasn't re-confirmed within max_unconfirmed_seconds
        if self._tracked_box is not None:
            if (now - self._last_confirmed_time) > self.max_unconfirmed_seconds:
                self._clear_tracker()
            else:
                return PhoneDetectionResult(
                    detected=True,
                    boxes=[self._tracked_box],
                    max_score=self._tracked_box.score,
                    tracking_mode="LOCKED" if fresh_match else "TRACKING",
                )

        return PhoneDetectionResult(detected=False, tracking_mode="IDLE")
