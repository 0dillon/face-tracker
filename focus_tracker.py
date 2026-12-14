"""Real-time head pose and eye gaze tracker using MediaPipe Face Landmarker."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np


# MediaPipe 478-landmark indices for eyes & irises
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]

FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LEFT_BROW_INDICES = [70, 63, 105, 66, 107]
RIGHT_BROW_INDICES = [336, 296, 334, 293, 300]
NOSE_TIP_INDEX = 1

LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374


@dataclass
class TrackerConfig:
    """Thresholds for deciding whether the user is distracted."""

    # Relative to calibrated baseline (degrees)
    pitch_down_threshold: float = 12.0      # Looking down (e.g. phone in hand)
    pitch_up_threshold: float = 20.0        # Looking way up
    yaw_away_threshold: float = 22.0        # Turning head left/right

    # Relative iris/blendshape gaze thresholds
    gaze_down_blendshape: float = 0.55      # MediaPipe eyeLookDown score (0..1)
    gaze_side_blendshape: float = 0.60      # MediaPipe eyeLookOut/In score (0..1)
    gaze_y_delta_threshold: float = 0.18    # Vertical iris shift below baseline
    gaze_x_delta_threshold: float = 0.24    # Horizontal iris shift from baseline

    # Exponential moving average smoothing factor (0..1, higher = faster response)
    smoothing: float = 0.45


@dataclass
class CalibrationBaseline:
    pitch: float = 0.0
    yaw: float = 0.0
    gaze_x: float = 0.5
    gaze_y: float = 0.5
    calibrated: bool = False


@dataclass
class FocusMetrics:
    face_detected: bool = False
    distracted: bool = False
    reason: str = "NO FACE"

    # Raw & smoothed angles (degrees; positive pitch = head tilted down)
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0

    # Relative to baseline
    rel_pitch: float = 0.0
    rel_yaw: float = 0.0

    # Normalized iris position within eye box (0..1)
    gaze_x: float = 0.5
    gaze_y: float = 0.5
    gaze_down_score: float = 0.0
    gaze_side_score: float = 0.0

    head_status: str = "NO FACE"
    gaze_status: str = "N/A"

    # Pixel coordinates for debug & HUD drawing
    left_eye_pts: list[tuple[int, int]] = field(default_factory=list)
    right_eye_pts: list[tuple[int, int]] = field(default_factory=list)
    left_iris: Optional[tuple[int, int]] = None
    right_iris: Optional[tuple[int, int]] = None
    left_iris_radius: int = 4
    right_iris_radius: int = 4
    nose_tip: Optional[tuple[int, int]] = None
    face_box: Optional[tuple[int, int, int, int]] = None
    face_oval_pts: list[tuple[int, int]] = field(default_factory=list)
    left_brow_pts: list[tuple[int, int]] = field(default_factory=list)
    right_brow_pts: list[tuple[int, int]] = field(default_factory=list)
    all_landmarks: list[tuple[int, int]] = field(default_factory=list)


def _rotation_matrix_to_euler_deg(matrix_4x4: np.ndarray) -> tuple[float, float, float]:
    """Extract (pitch, yaw, roll) in degrees from MediaPipe's 4x4 facial transform matrix.

    Convention returned:
      - pitch > 0 : head tilted DOWN (looking at phone)
      - yaw   > 0 : head turned RIGHT, yaw < 0 : head turned LEFT
      - roll  > 0 : head tilted sideways
    """
    r = matrix_4x4[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(r[2, 1], r[2, 2])
        y = math.atan2(-r[2, 0], sy)
        z = math.atan2(r[1, 0], r[0, 0])
    else:
        x = math.atan2(-r[1, 2], r[1, 1])
        y = math.atan2(-r[2, 0], sy)
        z = 0.0

    # In MediaPipe's camera coordinate frame, tilting the head down yields positive x rotation.
    pitch = math.degrees(x)
    yaw = math.degrees(y)
    roll = math.degrees(z)
    return pitch, yaw, roll


class FocusTracker:
    """Wraps MediaPipe FaceLandmarker to estimate head pose, eye gaze, and distraction."""

    def __init__(self, model_path: str | Path, config: Optional[TrackerConfig] = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found at {self.model_path}. "
                "Please download face_landmarker.task into the models/ directory."
            )

        self.config = config or TrackerConfig()
        self.baseline = CalibrationBaseline()

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

        self._last_timestamp_ms = -1
        self._smooth_pitch: Optional[float] = None
        self._smooth_yaw: Optional[float] = None
        self._smooth_gaze_x: Optional[float] = None
        self._smooth_gaze_y: Optional[float] = None
        self._last_raw: Optional[tuple[float, float, float, float]] = None

    def close(self) -> None:
        self._landmarker.close()

    def calibrate_current(self) -> bool:
        """Set the current smoothed head pose & gaze as the neutral 'focused' baseline."""
        if self._last_raw is None:
            return False
        pitch, yaw, gaze_x, gaze_y = self._last_raw
        self.baseline = CalibrationBaseline(
            pitch=pitch,
            yaw=yaw,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            calibrated=True,
        )
        return True

    def reset_calibration(self) -> None:
        self.baseline = CalibrationBaseline()

    def _ema(self, prev: Optional[float], val: float) -> float:
        if prev is None:
            return val
        a = self.config.smoothing
        return a * val + (1.0 - a) * prev

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FocusMetrics:
        """Analyze a BGR frame and return FocusMetrics."""
        # MediaPipe VIDEO mode requires strictly increasing timestamps.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        metrics = FocusMetrics()
        if not result.face_landmarks:
            metrics.face_detected = False
            metrics.distracted = False
            metrics.reason = "NO FACE"
            metrics.head_status = "NO FACE"
            return metrics

        metrics.face_detected = True
        h, w = frame_bgr.shape[:2]
        landmarks = result.face_landmarks[0]

        # 1. Head pose from MediaPipe 4x4 transformation matrix
        if result.facial_transformation_matrixes:
            mat = np.array(result.facial_transformation_matrixes[0], dtype=np.float64)
            raw_pitch, raw_yaw, raw_roll = _rotation_matrix_to_euler_deg(mat)
        else:
            raw_pitch, raw_yaw, raw_roll = 0.0, 0.0, 0.0

        # 2. Iris & eye box geometry for gaze ratios + visual overlay
        def pt(idx: int) -> tuple[int, int]:
            lm = landmarks[idx]
            return int(lm.x * w), int(lm.y * h)

        metrics.left_eye_pts = [pt(i) for i in LEFT_EYE_CONTOUR]
        metrics.right_eye_pts = [pt(i) for i in RIGHT_EYE_CONTOUR]
        metrics.face_oval_pts = [pt(i) for i in FACE_OVAL_INDICES]
        metrics.left_brow_pts = [pt(i) for i in LEFT_BROW_INDICES]
        metrics.right_brow_pts = [pt(i) for i in RIGHT_BROW_INDICES]
        metrics.nose_tip = pt(NOSE_TIP_INDEX)
        metrics.all_landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        xs = [p[0] for p in metrics.face_oval_pts]
        ys = [p[1] for p in metrics.face_oval_pts]
        if xs and ys:
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            metrics.face_box = (x0, y0, x1 - x0, y1 - y0)

        raw_gaze_x, raw_gaze_y = 0.5, 0.5
        if len(landmarks) >= 478:
            metrics.left_iris = pt(LEFT_IRIS_INDICES[0])
            metrics.right_iris = pt(RIGHT_IRIS_INDICES[0])
            l_edge = pt(LEFT_IRIS_INDICES[1])
            r_edge = pt(RIGHT_IRIS_INDICES[1])
            metrics.left_iris_radius = max(3, int(math.hypot(l_edge[0] - metrics.left_iris[0], l_edge[1] - metrics.left_iris[1])))
            metrics.right_iris_radius = max(3, int(math.hypot(r_edge[0] - metrics.right_iris[0], r_edge[1] - metrics.right_iris[1])))

            # Compute horizontal & vertical iris ratio inside each eye
            lx = (landmarks[468].x - landmarks[LEFT_EYE_OUTER].x) / (
                (landmarks[LEFT_EYE_INNER].x - landmarks[LEFT_EYE_OUTER].x) + 1e-6
            )
            rx = (landmarks[473].x - landmarks[RIGHT_EYE_INNER].x) / (
                (landmarks[RIGHT_EYE_OUTER].x - landmarks[RIGHT_EYE_INNER].x) + 1e-6
            )
            ly = (landmarks[468].y - landmarks[LEFT_EYE_TOP].y) / (
                (landmarks[LEFT_EYE_BOTTOM].y - landmarks[LEFT_EYE_TOP].y) + 1e-6
            )
            ry = (landmarks[473].y - landmarks[RIGHT_EYE_TOP].y) / (
                (landmarks[RIGHT_EYE_BOTTOM].y - landmarks[RIGHT_EYE_TOP].y) + 1e-6
            )
            raw_gaze_x = float(np.clip((lx + rx) * 0.5, 0.0, 1.0))
            raw_gaze_y = float(np.clip((ly + ry) * 0.5, 0.0, 1.0))

        # 3. Eye blendshapes (robust to glasses & small head shifts)
        gaze_down_score = 0.0
        gaze_side_score = 0.0
        if result.face_blendshapes:
            bs = {b.category_name: b.score for b in result.face_blendshapes[0]}
            gaze_down_score = 0.5 * (
                bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)
            )
            look_left = 0.5 * (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0))
            look_right = 0.5 * (bs.get("eyeLookInLeft", 0.0) + bs.get("eyeLookOutRight", 0.0))
            gaze_side_score = max(look_left, look_right)

        # Smooth signals
        self._smooth_pitch = self._ema(self._smooth_pitch, raw_pitch)
        self._smooth_yaw = self._ema(self._smooth_yaw, raw_yaw)
        self._smooth_gaze_x = self._ema(self._smooth_gaze_x, raw_gaze_x)
        self._smooth_gaze_y = self._ema(self._smooth_gaze_y, raw_gaze_y)
        self._last_raw = (
            self._smooth_pitch,
            self._smooth_yaw,
            self._smooth_gaze_x,
            self._smooth_gaze_y,
        )

        metrics.pitch = self._smooth_pitch
        metrics.yaw = self._smooth_yaw
        metrics.roll = raw_roll
        metrics.gaze_x = self._smooth_gaze_x
        metrics.gaze_y = self._smooth_gaze_y
        metrics.gaze_down_score = gaze_down_score
        metrics.gaze_side_score = gaze_side_score

        rel_pitch = metrics.pitch - self.baseline.pitch
        rel_yaw = metrics.yaw - self.baseline.yaw
        rel_gaze_y = metrics.gaze_y - self.baseline.gaze_y
        rel_gaze_x = abs(metrics.gaze_x - self.baseline.gaze_x)

        metrics.rel_pitch = rel_pitch
        metrics.rel_yaw = rel_yaw

        # 4. Evaluate distraction conditions
        cfg = self.config
        head_down = rel_pitch > cfg.pitch_down_threshold
        head_up = rel_pitch < -cfg.pitch_up_threshold
        head_away = abs(rel_yaw) > cfg.yaw_away_threshold

        gaze_down = (
            gaze_down_score > cfg.gaze_down_blendshape
            or rel_gaze_y > cfg.gaze_y_delta_threshold
        )
        gaze_away = (
            gaze_side_score > cfg.gaze_side_blendshape
            or rel_gaze_x > cfg.gaze_x_delta_threshold
        )

        if head_down:
            metrics.head_status = "DOWN"
        elif head_away:
            metrics.head_status = "AWAY"
        elif head_up:
            metrics.head_status = "UP"
        else:
            metrics.head_status = "OK"

        if gaze_down:
            metrics.gaze_status = "DOWN"
        elif gaze_away:
            metrics.gaze_status = "AWAY"
        else:
            metrics.gaze_status = "CENTER"

        if head_down:
            metrics.distracted = True
            metrics.reason = "HEAD DOWN (PHONE?)"
        elif head_away:
            metrics.distracted = True
            metrics.reason = "LOOKING AWAY"
        elif head_up:
            metrics.distracted = True
            metrics.reason = "LOOKING UP"
        elif gaze_down:
            metrics.distracted = True
            metrics.reason = "EYES DOWN"
        elif gaze_away:
            metrics.distracted = True
            metrics.reason = "EYES AWAY"
        else:
            metrics.distracted = False
            metrics.reason = "FOCUSED"

        return metrics
