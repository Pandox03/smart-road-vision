"""Perspective-aware vehicle speed estimation (km/h) from ByteTrack trajectories."""

from __future__ import annotations

from collections import defaultdict, deque
import cv2
import numpy as np


# Approximate real-world vehicle widths (meters) used for local meters-per-pixel scale
REAL_WIDTH_M: dict[str, float] = {
    "car": 1.85,
    "truck": 2.45,
    "bus": 2.50,
    "motorcycle": 0.85,
    "bicycle": 0.65,
    "person": 0.55,
}


class SpeedEstimator:
    """
    Estimate vehicle speed in km/h from ByteTrack bounding boxes.

    Uses each vehicle's bottom-center road contact point (cx, y2) and a
    perspective-aware local scale (real_width_m / bbox_width_px) smoothed
    over a short sliding window so distant and nearby cars share a consistent
    metric estimate without manual camera calibration.
    """

    def __init__(
        self,
        fps: float,
        vid_stride: int = 1,
        window: int = 6,
        ema_alpha: float = 0.25,
        min_samples: int = 4,
        max_kmh: float = 180.0,
        vertical_scale: float = 10.0,
    ) -> None:
        self.fps = max(float(fps), 1.0)
        self.vid_stride = max(int(vid_stride), 1)
        self.window = max(int(window), 2)
        self.ema_alpha = ema_alpha
        self.min_samples = min_samples
        self.max_kmh = max_kmh
        # Foreshortening factor: longitudinal (y) pixels cover more road meters than lateral (x) pixels
        self.vertical_scale = vertical_scale

        # track_id -> deque of (frame_idx, cx, y2, mpp)
        self._history: dict[int, deque[tuple[int, float, float, float]]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self._ema_kmh: dict[int, float] = {}
        self._samples_kmh: dict[int, list[float]] = defaultdict(list)

    def update(
        self,
        track_id: int,
        class_name: str,
        xyxy: tuple[float, float, float, float],
        frame_idx: int,
    ) -> float | None:
        """Record a detection for track_id and return smoothed speed in km/h (or None if warming up)."""
        x1, y1, x2, y2 = xyxy
        w_px = max(float(x2 - x1), 1.0)
        cx = 0.5 * (x1 + x2)
        real_w = REAL_WIDTH_M.get(class_name, 1.85)
        mpp = real_w / w_px

        hist = self._history[track_id]
        hist.append((frame_idx, cx, float(y2), mpp))

        if len(hist) < self.min_samples:
            return self._ema_kmh.get(track_id)

        f0, cx0, y0, mpp0 = hist[0]
        f1, cx1, y1_pt, mpp1 = hist[-1]
        df = f1 - f0
        if df <= 0:
            return self._ema_kmh.get(track_id)

        dt = df / self.fps
        # Average local scale across the window for perspective stability
        avg_mpp = 0.5 * (mpp0 + mpp1)
        dx_px = cx1 - cx0
        dy_px = y1_pt - y0
        # Ignore tiny sub-pixel jitter on stationary objects
        if float(np.hypot(dx_px, dy_px)) < 2.0:
            raw_kmh = 0.0
        else:
            dx_m = dx_px * avg_mpp
            dy_m = dy_px * avg_mpp * self.vertical_scale
            dist_m = float(np.hypot(dx_m, dy_m))
            raw_kmh = (dist_m / dt) * 3.6
            raw_kmh = float(np.clip(raw_kmh, 0.0, self.max_kmh))

        prev = self._ema_kmh.get(track_id)
        smoothed = raw_kmh if prev is None else (self.ema_alpha * raw_kmh + (1.0 - self.ema_alpha) * prev)
        self._ema_kmh[track_id] = smoothed
        self._samples_kmh[track_id].append(smoothed)
        return smoothed

    def track_summary(self, track_id: int) -> dict[str, float | None]:
        """Return avg and max estimated speed (km/h) for a track."""
        vals = self._samples_kmh.get(track_id)
        if not vals:
            return {"avg_speed_kmh": None, "max_speed_kmh": None}
        return {
            "avg_speed_kmh": round(float(np.mean(vals)), 1),
            "max_speed_kmh": round(float(np.max(vals)), 1),
        }


def draw_speed_badge(
    frame_bgr: np.ndarray,
    xyxy: tuple[int, int, int, int],
    speed_kmh: float | None,
    limit_kmh: float | None = None,
) -> None:
    """Draw a compact estimated-speed badge near the bottom of the vehicle box."""
    if speed_kmh is None:
        return
    x1, y1, x2, y2 = map(int, xyxy)
    h, w = frame_bgr.shape[:2]
    over = limit_kmh is not None and speed_kmh > limit_kmh
    bg = (30, 35, 220) if over else (25, 30, 38)
    border = (80, 90, 255) if over else (0, 215, 255)
    label = f"~{int(round(speed_kmh))} km/h"

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    bx1 = max(2, min(x1, w - tw - 12))
    by2 = min(h - 2, y2 + th + 10)
    by1 = max(0, by2 - th - 8)
    bx2 = min(w - 2, bx1 + tw + 10)

    cv2.rectangle(frame_bgr, (bx1, by1), (bx2, by2), bg, -1)
    cv2.rectangle(frame_bgr, (bx1, by1), (bx2, by2), border, 1)
    cv2.putText(
        frame_bgr,
        label,
        (bx1 + 5, by2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
