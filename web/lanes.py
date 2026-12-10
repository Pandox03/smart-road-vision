"""Classical lane-line detection (OpenCV) — no extra dataset / training."""

from __future__ import annotations

import cv2
import numpy as np


def _roi_mask(edges: np.ndarray) -> np.ndarray:
    h, w = edges.shape[:2]
    mask = np.zeros_like(edges)
    # Bottom trapezoid — works for dashcam / forward road views
    polygon = np.array(
        [
            [
                (int(0.08 * w), h - 1),
                (int(0.42 * w), int(0.58 * h)),
                (int(0.58 * w), int(0.58 * h)),
                (int(0.92 * w), h - 1),
            ]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def _average_line(lines: list[tuple[float, float]], y1: int, y2: int) -> tuple[int, int, int, int] | None:
    if not lines:
        return None
    slope = float(np.median([s for s, _ in lines]))
    intercept = float(np.median([i for _, i in lines]))
    if abs(slope) < 1e-3:
        return None
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return x1, y1, x2, y2


def detect_lanes(frame_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Detect lane line segments and return an overlay image + segment count.
    Uses Canny + HoughLinesP in a road ROI (fast, no YOLO).
    """
    h, w = frame_bgr.shape[:2]
    overlay = np.zeros_like(frame_bgr)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    cropped = _roi_mask(edges)

    segments = cv2.HoughLinesP(
        cropped,
        rho=1,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=max(30, w // 20),
        maxLineGap=max(40, w // 15),
    )

    n_seg = 0
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []

    if segments is not None:
        flat = segments.reshape(-1, 4)
        n_seg = len(flat)
        for x1, y1, x2, y2 in flat:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < 0.35:  # nearly horizontal → ignore
                continue
            intercept = y1 - slope * x1
            if slope < 0:
                left.append((slope, intercept))
            else:
                right.append((slope, intercept))

    # Draw only fitted left/right lanes (cleaner demo than raw Hough noise)
    y_bottom = h - 1
    y_top = int(0.60 * h)
    drawn = 0
    for pts in (
        _average_line(left, y_bottom, y_top),
        _average_line(right, y_bottom, y_top),
    ):
        if pts is not None:
            x1, y1, x2, y2 = pts
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 90), 8)
            drawn += 1
    # Fallback: if fit failed, show a few strong raw segments
    if drawn == 0 and segments is not None:
        for x1, y1, x2, y2 in flat[:12]:
            cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 255), 3)

    return overlay, n_seg


def draw_lanes(frame_bgr: np.ndarray, lane_overlay: np.ndarray, alpha: float = 0.75) -> np.ndarray:
    """Blend lane overlay onto an annotated frame."""
    if lane_overlay is None:
        return frame_bgr
    # Only blend where overlay has content
    mask = np.any(lane_overlay > 0, axis=2)
    out = frame_bgr.copy()
    out[mask] = cv2.addWeighted(frame_bgr, 1 - alpha, lane_overlay, alpha, 0)[mask]
    return out
