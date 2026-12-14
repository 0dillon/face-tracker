"""Clean, minimal webcam overlay with faint 3D face mesh and corner attitude ball."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from focus_tracker import FocusMetrics, TrackerConfig
from phone_detector import PhoneDetectionResult


# Precompute unique undirected tessellation edges once for fast vectorized drawing
_TESS_EDGES = np.array(
    sorted({(min(c.start, c.end), max(c.start, c.end)) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION}),
    dtype=np.int32,
)


@dataclass
class SessionStats:
    focused_seconds: float = 0.0
    distracted_seconds: float = 0.0
    current_streak: float = 0.0
    best_streak: float = 0.0
    alert_count: int = 0


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


_FONT_SMALL = _load_font(17, bold=False)
_FONT_MED = _load_font(18, bold=True)
_FONT_STATUS = _load_font(22, bold=True)
_FONT_HINT = _load_font(14, bold=False)


def _draw_shadow_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    x, y = pos
    draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)


def _draw_faint_face_mesh(
    frame: np.ndarray,
    all_landmarks: list[tuple[int, int]],
    color_bgr: tuple[int, int, int],
    alpha: float = 0.18,
) -> None:
    """Draw a delicate, faint triangulated grid mesh across the face."""
    if len(all_landmarks) < 468:
        return

    pts = np.asarray(all_landmarks, dtype=np.int32)
    segments = pts[_TESS_EDGES]  # shape: (M, 2, 2)

    overlay = frame.copy()
    cv2.polylines(overlay, list(segments), isClosed=False, color=color_bgr, thickness=1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _draw_attitude_ball(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    metrics: FocusMetrics,
    config: TrackerConfig,
    accent_bgr: tuple[int, int, int],
) -> None:
    """Draw the floating circular head-pose ball in the top-right corner."""
    # Translucent dark circular backdrop
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), radius, (18, 20, 24), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.58, frame, 0.42, 0, frame)

    # Outer & inner rings + subtle crosshairs
    cv2.circle(frame, (cx, cy), radius, (120, 128, 138), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), int(radius * 0.52), (65, 70, 78), 1, cv2.LINE_AA)
    cv2.line(frame, (cx - radius + 4, cy), (cx + radius - 4, cy), (60, 65, 72), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - radius + 4), (cx, cy + radius - 4), (60, 65, 72), 1, cv2.LINE_AA)

    # Safe zone ellipse matching pitch/yaw thresholds
    max_deg = 35.0
    safe_rx = max(6, min(radius - 3, int((config.yaw_away_threshold / max_deg) * radius)))
    safe_ry = max(6, min(radius - 3, int((config.pitch_down_threshold / max_deg) * radius)))
    cv2.ellipse(frame, (cx, cy), (safe_rx, safe_ry), 0, 0, 360, (80, 165, 95), 1, cv2.LINE_AA)

    # Live head-pose tracking dot
    if metrics.face_detected:
        px = int(np.clip(metrics.rel_yaw / max_deg, -0.92, 0.92) * radius)
        py = int(np.clip(metrics.rel_pitch / max_deg, -0.92, 0.92) * radius)
        dot = (cx + px, cy + py)
        cv2.line(frame, (cx, cy), dot, accent_bgr, 1, cv2.LINE_AA)
        cv2.circle(frame, dot, 5, accent_bgr, -1, cv2.LINE_AA)
        cv2.circle(frame, dot, 2, (255, 255, 255), -1, cv2.LINE_AA)


def _draw_phone_boxes(
    frame: np.ndarray,
    phone_result: PhoneDetectionResult,
) -> list[tuple[int, int, str]]:
    """Draw clean corner-bracket boxes around detected phones and return label anchors."""
    labels: list[tuple[int, int, str]] = []
    if not phone_result.detected or not phone_result.boxes:
        return labels

    red_bgr = (75, 75, 255)
    overlay = frame.copy()
    for box in phone_result.boxes:
        cv2.rectangle(overlay, (box.x, box.y), (box.x + box.w, box.y + box.h), red_bgr, -1)
    cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)

    for box in phone_result.boxes:
        x, y, bw, bh = box.x, box.y, box.w, box.h
        x2, y2 = x + bw, y + bh
        L = max(8, min(18, bw // 3, bh // 3))

        # Subtle outline + crisp corner brackets
        cv2.rectangle(frame, (x, y), (x2, y2), (95, 95, 200), 1, cv2.LINE_AA)
        for p1, p2 in (
            ((x, y), (x + L, y)),
            ((x, y), (x, y + L)),
            ((x2, y), (x2 - L, y)),
            ((x2, y), (x2, y + L)),
            ((x, y2), (x + L, y2)),
            ((x, y2), (x, y2 - L)),
            ((x2, y2), (x2 - L, y2)),
            ((x2, y2), (x2, y2 - L)),
        ):
            cv2.line(frame, p1, p2, red_bgr, 2, cv2.LINE_AA)

        labels.append((x, max(4, y - 22), f"PHONE {int(box.score * 100)}%"))

    return labels


def draw_tactical_hud(
    frame: np.ndarray,
    metrics: FocusMetrics,
    config: TrackerConfig,
    stats: SessionStats,
    calibrated: bool,
    paused: bool,
    muted: bool,
    show_landmarks: bool,
    alert_active: bool,
    distracted_for: float,
    grace_seconds: float,
    fps: float,
    phone_result: PhoneDetectionResult | None = None,
    phone_enabled: bool = True,
) -> None:
    """Draw faint face grid mesh, phone boxes, corner attitude ball, and minimal text."""
    h, w = frame.shape[:2]
    phone_detected = bool(phone_enabled and phone_result is not None and phone_result.detected)

    # Pick accent color (BGR for OpenCV, RGB for Pillow)
    if paused:
        accent_bgr = (60, 200, 255)
        status_text = "PAUSED"
        status_rgb = (255, 200, 60)
    elif phone_detected and alert_active:
        accent_bgr = (75, 75, 255)
        status_text = "PHONE DETECTED"
        status_rgb = (255, 75, 75)
    elif phone_detected:
        accent_bgr = (60, 200, 255)
        status_text = "PUT PHONE DOWN"
        status_rgb = (255, 200, 60)
    elif not metrics.face_detected:
        accent_bgr = (180, 185, 195)
        status_text = "NO FACE"
        status_rgb = (190, 195, 205)
    elif alert_active:
        accent_bgr = (75, 75, 255)
        status_text = "OFF SCREEN"
        status_rgb = (255, 75, 75)
    elif metrics.distracted:
        accent_bgr = (60, 200, 255)
        status_text = "LOOKING AWAY"
        status_rgb = (255, 200, 60)
    else:
        accent_bgr = (100, 240, 110)
        status_text = "ON SCREEN"
        status_rgb = (80, 245, 110)

    # 1. Faint triangulated face grid mesh + crisp eye outlines
    if show_landmarks and metrics.face_detected:
        mesh_bgr = (225, 240, 235) if not metrics.distracted else (120, 120, 255)
        _draw_faint_face_mesh(frame, metrics.all_landmarks, color_bgr=mesh_bgr, alpha=0.18)

        for pts in (metrics.left_eye_pts, metrics.right_eye_pts):
            if pts:
                arr = np.array(pts, dtype=np.int32)
                cv2.polylines(frame, [arr], isClosed=True, color=accent_bgr, thickness=1, lineType=cv2.LINE_AA)

    # 1b. Phone target boxes
    phone_labels: list[tuple[int, int, str]] = []
    if phone_enabled and phone_result is not None:
        phone_labels = _draw_phone_boxes(frame, phone_result)

    # 2. Floating circular attitude ball in the top-right corner
    ball_radius = 48
    _draw_attitude_ball(
        frame,
        cx=w - ball_radius - 22,
        cy=ball_radius + 20,
        radius=ball_radius,
        metrics=metrics,
        config=config,
        accent_bgr=accent_bgr,
    )

    # 3. Crisp minimal text in the top-left corner + phone box labels
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    soft_white = (235, 240, 245)
    muted_gray = (190, 195, 205)
    green_rgb = (80, 245, 110)
    red_rgb = (255, 75, 75)

    for lx, ly, ltxt in phone_labels:
        _draw_shadow_text(draw, (lx, ly), ltxt, _FONT_HINT, red_rgb)

    x, y = 20, 16
    _draw_shadow_text(draw, (x, y), f"GAZE: {metrics.gaze_status}", _FONT_SMALL, soft_white)
    _draw_shadow_text(
        draw,
        (x, y + 24),
        f"Pitch: {metrics.rel_pitch:+.1f}°   Yaw: {metrics.rel_yaw:+.1f}°",
        _FONT_SMALL,
        soft_white,
    )
    _draw_shadow_text(
        draw,
        (x, y + 48),
        f"HEAD: {metrics.head_status}",
        _FONT_MED,
        green_rgb if metrics.head_status == "OK" else red_rgb,
    )
    if phone_enabled:
        _draw_shadow_text(
            draw,
            (x, y + 72),
            "PHONE: DETECTED" if phone_detected else "PHONE: CLEAR",
            _FONT_SMALL,
            red_rgb if phone_detected else green_rgb,
        )
        status_y = y + 98
    else:
        status_y = y + 76

    _draw_shadow_text(draw, (x, status_y), status_text, _FONT_STATUS, status_rgb)

    hints: list[str] = []
    if not calibrated:
        hints.append("Press C to calibrate")
    if not phone_enabled:
        hints.append("Phone off (T)")
    if muted:
        hints.append("Muted")
    if hints:
        _draw_shadow_text(draw, (x, status_y + 32), " · ".join(hints), _FONT_HINT, muted_gray)

    frame[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
