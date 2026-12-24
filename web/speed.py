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

LANE_WIDTH_M = 3.50


def _x_on_curve(pts: np.ndarray, y: float) -> float | None:
    if pts is None or len(pts) < 2:
        return None
    ys = pts[:, 1].astype(np.float64)
    xs = pts[:, 0].astype(np.float64)
    if y < float(ys.min()) - 2 or y > float(ys.max()) + 2:
        return None
    order = np.argsort(ys)
    return float(np.interp(y, ys[order], xs[order]))


class SpeedEstimator:
    """
    Estimate vehicle speed in km/h from ByteTrack bounding boxes.

    Lateral scale comes from vehicle width (real_width / bbox_width).
    Longitudinal scale grows as the vehicle approaches the horizon, so a car
    that is still far away is not reported much slower than the same car
    when it gets closer. Far boxes are checked for detector jumps, and a far
    speed that runs above the track slope is pulled back to that slope.
    When a stable lane pair is visible, a road homography gives a second speed
    and the two estimates are averaged only if they agree.
    """

    def __init__(
        self,
        fps: float,
        vid_stride: int = 1,
        window: int = 12,
        ema_alpha: float = 0.22,
        min_samples: int = 6,
        max_kmh: float = 180.0,
        frame_w: int = 1920,
        frame_h: int = 1080,
        horizon_ratio: float = 0.30,
        k_near: float = 10.0,
        foreshorten_power: float = 0.50,
    ) -> None:
        self.fps = max(float(fps), 1.0)
        self.vid_stride = max(int(vid_stride), 1)
        self.window = max(int(window), 2)
        self.ema_alpha = ema_alpha
        self.min_samples = min_samples
        self.max_kmh = max_kmh
        self.horizon_ratio = horizon_ratio
        self.k_near = k_near
        self.foreshorten_power = foreshorten_power
        self.set_frame_size(frame_w, frame_h)

        # track_id -> deque of (frame_idx, cx, y2, mpp)
        self._history: dict[int, deque[tuple[int, float, float, float]]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self._widths: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=5))
        self._meter_hist: dict[int, deque[tuple[int, float, float]]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self._ema_kmh: dict[int, float] = {}
        self._ema_width: dict[int, float] = {}
        self._ema_lane: dict[int, float] = {}
        self._lane_trust: dict[int, bool] = {}
        self._samples_kmh: dict[int, list[float]] = defaultdict(list)
        self._homography: np.ndarray | None = None
        self._homography_age = 0
        self._pair_lock: tuple[float, float] | None = None
        self._locked_width_m: float | None = None
        self._pending_pair: tuple[float, float, float] | None = None
        self._corner_hist: deque[np.ndarray] = deque(maxlen=9)
        self._length_hist: deque[float] = deque(maxlen=9)
        self._pending_geom: tuple[np.ndarray, float] | None = None
        self._valid_h_count = 0
        self._homography_frozen = False
        self._vehicle_boxes: list[tuple[int, int, int, int]] = []
        self._far_anchor: dict[int, tuple[int, float]] = {}
        self.lane_speed_frames = 0

    def set_frame_size(self, frame_w: int, frame_h: int) -> None:
        """Set image size so foreshortening can use distance below the horizon."""
        self.frame_w = max(int(frame_w), 1)
        self.frame_h = max(int(frame_h), 1)
        self.horizon_y = self.horizon_ratio * self.frame_h

    def set_lane_curves(
        self,
        curves: list[np.ndarray] | None,
        vehicle_boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> None:
        """Rebuild the road homography from the lane lines of the current frame."""
        self._vehicle_boxes = vehicle_boxes or []
        if self._homography_frozen and self._homography is not None:
            return
        self._pending_pair = None
        self._pending_geom = None
        built = self._build_homography(curves or [])
        if built is not None and self._homography_is_stable(built):
            self._homography = built
            self._homography_age = 0
            if self._pending_pair is not None:
                self._pair_lock = (self._pending_pair[0], self._pending_pair[1])
                self._locked_width_m = self._pending_pair[2]
            if self._pending_geom is not None:
                self._corner_hist.append(self._pending_geom[0])
                self._length_hist.append(self._pending_geom[1])
            self._valid_h_count += 1
            if self._valid_h_count >= 12 and len(self._corner_hist) >= 5:
                self._homography_frozen = True
            return
        # Keep the last good map for a short gap so a missing lane line
        # does not reset every track. Drop it quickly if the road map is lost.
        self._homography_age += 1
        if self._homography_age > 8:
            self._homography = None
            self._pair_lock = None
            self._locked_width_m = None
            self._corner_hist.clear()
            self._length_hist.clear()
            self._valid_h_count = 0
            self._homography_frozen = False

    def _curve_samples(self, curves: list[np.ndarray], y: float) -> list[tuple[float, float, np.ndarray]]:
        """Return (x_near, x_far, curve) for lines that span the calibration band."""
        y_near = 0.90 * self.frame_h
        y_far = 0.64 * self.frame_h
        samples: list[tuple[float, float, np.ndarray]] = []
        for pts in curves:
            x_near = _x_on_curve(pts, y_near)
            x_far = _x_on_curve(pts, y_far)
            if x_near is None or x_far is None:
                continue
            if not (8.0 <= x_near <= self.frame_w - 8.0 and 8.0 <= x_far <= self.frame_w - 8.0):
                continue
            samples.append((float(x_near), float(x_far), pts))
        samples.sort(key=lambda item: item[0])
        kept: list[tuple[float, float, np.ndarray]] = []
        for sample in samples:
            if kept and abs(sample[0] - kept[-1][0]) < 28.0:
                continue
            kept.append(sample)
        return kept

    def _gap_width_m(self, gap_px: float) -> float | None:
        """Snap a pixel gap to a whole number of 3.5 m lanes."""
        widths = [
            max(1, b[2] - b[0])
            for b in self._vehicle_boxes
            if b[3] >= 0.68 * self.frame_h and (b[2] - b[0]) > 80
        ]
        if not widths:
            return self._locked_width_m
        car_px = float(np.median(widths))
        meters = gap_px * (1.85 / max(car_px, 1.0))
        n_lanes = int(round(meters / LANE_WIDTH_M))
        if n_lanes < 1 or n_lanes > 3:
            return None
        snapped = LANE_WIDTH_M * n_lanes
        if abs(meters - snapped) > 0.34 * snapped:
            return None
        return snapped

    def _select_lane_pair(
        self, curves: list[np.ndarray]
    ) -> tuple[tuple[float, float, np.ndarray], tuple[float, float, np.ndarray]] | None:
        samples = self._curve_samples(curves, 0.90 * self.frame_h)
        if len(samples) < 2:
            return None
        candidates: list[tuple[float, tuple[float, float, np.ndarray], tuple[float, float, np.ndarray]]] = []
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                left, right = samples[i], samples[j]
                gap = right[0] - left[0]
                far_gap = right[1] - left[1]
                if gap < 0.16 * self.frame_w or gap > 0.62 * self.frame_w:
                    continue
                # The same two lines must stay ordered and converge toward the horizon.
                if far_gap < 0.55 * gap or far_gap > 0.96 * gap:
                    continue
                mid = 0.5 * (left[0] + right[0])
                score = abs(mid - 0.5 * self.frame_w)
                candidates.append((score, left, right))
        if not candidates:
            return None
        if self._pair_lock is not None:
            lock_l, lock_r = self._pair_lock
            locked = [
                item
                for item in candidates
                if abs(item[1][0] - lock_l) <= 48.0 and abs(item[2][0] - lock_r) <= 48.0
            ]
            if locked:
                locked.sort(key=lambda item: abs(item[1][0] - lock_l) + abs(item[2][0] - lock_r))
                return locked[0][1], locked[0][2]
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1], candidates[0][2]

    def _build_homography(self, curves: list[np.ndarray]) -> np.ndarray | None:
        """Map a locked lane patch to meters. Lane width is the lateral ruler."""
        pair = self._select_lane_pair(curves)
        if pair is None:
            return None
        left, right = pair
        y_near = 0.90 * self.frame_h
        y_far = 0.64 * self.frame_h
        gap_near = right[0] - left[0]
        width_m = self._locked_width_m or self._gap_width_m(gap_near)
        if width_m is None:
            return None

        # Longitudinal length uses the same foreshortening already validated for
        # vehicle-width speed. A vanishing-point length was only a few meters on
        # this curved road and pulled every speed down.
        length_m = 0.0
        steps = 28
        prev_y = y_far
        for step in range(1, steps + 1):
            y = y_far + (y_near - y_far) * step / steps
            x_left = _x_on_curve(left[2], y)
            x_right = _x_on_curve(right[2], y)
            if x_left is None or x_right is None or x_right <= x_left + 8.0:
                return None
            mpp = width_m / (x_right - x_left)
            length_m += mpp * self._foreshorten(0.5 * (prev_y + y)) * (y - prev_y)
            prev_y = y
        if length_m < 10.0 or length_m > 48.0:
            return None

        src = np.array(
            [
                [left[0], y_near],
                [right[0], y_near],
                [right[1], y_far],
                [left[1], y_far],
            ],
            dtype=np.float32,
        )
        # The camera is fixed, so median lane corners over a short window
        # stop one noisy detection from shaking the road map.
        self._pending_geom = (src.copy(), float(length_m))
        corners = list(self._corner_hist) + [src]
        lengths = list(self._length_hist) + [float(length_m)]
        if len(corners) >= 3:
            src = np.median(np.stack(corners, axis=0), axis=0).astype(np.float32)
            length_m = float(np.median(lengths))
        dst = np.array(
            [
                [0.0, 0.0],
                [width_m, 0.0],
                [width_m, length_m],
                [0.0, length_m],
            ],
            dtype=np.float32,
        )
        self._pending_pair = (left[0], right[0], width_m)
        return cv2.getPerspectiveTransform(src, dst)

    def _homography_is_stable(self, candidate: np.ndarray) -> bool:
        if self._homography is None:
            return True
        probe = np.array([[[0.50 * self.frame_w, 0.84 * self.frame_h]]], dtype=np.float32)
        before = cv2.perspectiveTransform(probe, self._homography)[0, 0]
        after = cv2.perspectiveTransform(probe, candidate)[0, 0]
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            return False
        jump = float(np.hypot(after[0] - before[0], after[1] - before[1]))
        return jump <= 1.6

    def _to_road_meters(self, cx: float, y2: float) -> tuple[float, float] | None:
        if self._homography is None:
            return None
        pt = np.array([[[cx, y2]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self._homography)[0, 0]
        mx, my = float(mapped[0]), float(mapped[1])
        if not np.isfinite(mx) or not np.isfinite(my):
            return None
        # Allow a margin around the calibrated lane patch.
        if mx < -12.0 or mx > 20.0 or my < -25.0 or my > 120.0:
            return None
        return mx, my

    def _foreshorten(self, y2: float) -> float:
        """
        Ground-plane ratio: longitudinal meters per pixel / lateral meters per pixel.

        Near the horizon this ratio is large (one vertical pixel covers a long
        stretch of road). Near the camera it is smaller. A constant factor made
        far cars look slow and close cars look faster.
        """
        below = max(float(y2) - self.horizon_y, 12.0)
        below_ref = max(self.frame_h - self.horizon_y, 1.0)
        # power < 1 keeps the horizon correction from over-boosting far cars
        k = self.k_near * (below_ref / below) ** self.foreshorten_power
        return float(np.clip(k, 3.0, 36.0))

    def _box_clipped(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        return (
            x1 <= 8.0
            or y1 <= 8.0
            or x2 >= self.frame_w - 8.0
            or y2 >= self.frame_h - 8.0
        )

    def update(
        self,
        track_id: int,
        class_name: str,
        xyxy: tuple[float, float, float, float],
        frame_idx: int,
    ) -> float | None:
        """Record a detection for track_id and return smoothed speed in km/h."""
        x1, y1, x2, y2 = xyxy

        # Partial boxes at the frame edge have a wrong width and a stuck y2.
        if self._box_clipped(x1, y1, x2, y2):
            return self._ema_kmh.get(track_id)

        # Far boxes jump by several pixels when the detector flickers. Those
        # jumps are not road motion, but the horizon scale turns them into a
        # high speed. Keep the last stable contact point until the box settles.
        far_now = float(y2) < 0.62 * self.frame_h
        anchor = self._far_anchor.get(track_id)
        if anchor is not None and far_now:
            prev_f, prev_y = anchor
            gap = max(int(frame_idx) - int(prev_f), 1)
            max_step = (4.0 + 0.012 * max(prev_y - self.horizon_y, 0.0)) * gap
            if abs(float(y2) - prev_y) > max_step:
                return self._ema_kmh.get(track_id)
        self._far_anchor[track_id] = (int(frame_idx), float(y2))

        w_px = max(float(x2 - x1), 1.0)
        self._widths[track_id].append(w_px)
        w_med = float(np.median(self._widths[track_id]))
        cx = 0.5 * (x1 + x2)
        real_w = REAL_WIDTH_M.get(class_name, 1.85)
        mpp = real_w / max(w_med, 1.0)

        hist = self._history[track_id]
        hist.append((frame_idx, cx, float(y2), mpp))

        need = 10 if float(y2) < 0.55 * self.frame_h else self.min_samples
        if len(hist) < need:
            return self._ema_kmh.get(track_id)

        dist_m = 0.0
        for i in range(1, len(hist)):
            _, cx_a, y_a, mpp_a = hist[i - 1]
            _, cx_b, y_b, mpp_b = hist[i]
            mpp_i = 0.5 * (mpp_a + mpp_b)
            k = self._foreshorten(0.5 * (y_a + y_b))
            dx_m = (cx_b - cx_a) * mpp_i
            dy_m = (y_b - y_a) * mpp_i * k
            dist_m += float(np.hypot(dx_m, dy_m))

        df = hist[-1][0] - hist[0][0]
        if df <= 0:
            return self._ema_kmh.get(track_id)
        dt = df / self.fps

        # Near the horizon, y2 barely changes even when the car is moving, so a
        # short window reports an artificially low speed. Hold the previous
        # estimate until the contact point has clearly moved down the road.
        pix = float(np.hypot(hist[-1][1] - hist[0][1], hist[-1][2] - hist[0][2]))
        dy = abs(hist[-1][2] - hist[0][2])
        far = hist[-1][2] < (self.horizon_y + 0.20 * self.frame_h)
        if far and dy < 10.0:
            return self._ema_kmh.get(track_id)
        if pix < 2.5:
            width_kmh = 0.0
        else:
            width_kmh = float(np.clip((dist_m / dt) * 3.6, 0.0, self.max_kmh))

        # Path length grows when a far box jitters back and forth. The fitted
        # slope ignores that back-and-forth, so a far estimate cannot run away
        # from the motion the track actually made.
        if float(y2) < 0.62 * self.frame_h and len(hist) >= 6:
            rows = list(hist)
            t = np.array([r[0] for r in rows], dtype=np.float64)
            vx = float(np.polyfit(t, [r[1] for r in rows], 1)[0])
            vy = float(np.polyfit(t, [r[2] for r in rows], 1)[0])
            mpp_i = float(np.median([r[3] for r in rows]))
            k = self._foreshorten(float(np.median([r[2] for r in rows])))
            slope_kmh = float(
                np.clip(np.hypot(vx * mpp_i, vy * mpp_i * k) * self.fps * 3.6, 0.0, self.max_kmh)
            )
            if width_kmh > slope_kmh + 10.0:
                width_kmh = slope_kmh

        lane_kmh = self._lane_speed(track_id, cx, float(y2), frame_idx, dt_hint=dt)

        prev_w = self._ema_width.get(track_id)
        width_s = width_kmh if prev_w is None else (self.ema_alpha * width_kmh + (1.0 - self.ema_alpha) * prev_w)
        self._ema_width[track_id] = width_s

        lane_s = None
        if lane_kmh is not None:
            prev_l = self._ema_lane.get(track_id)
            lane_s = lane_kmh if prev_l is None else (self.ema_alpha * lane_kmh + (1.0 - self.ema_alpha) * prev_l)
            self._ema_lane[track_id] = lane_s

        # Blend the smoothed estimates. The lane map is smoother, but the
        # vehicle-width speed stays the anchor when the two disagree.
        smoothed = self._fuse_speeds(track_id, width_s, lane_s)
        self._ema_kmh[track_id] = smoothed
        self._samples_kmh[track_id].append(smoothed)
        return smoothed

    def _lane_speed(
        self,
        track_id: int,
        cx: float,
        y2: float,
        frame_idx: int,
        dt_hint: float,
    ) -> float | None:
        """Speed from the lane homography, in km/h, or None if the map is unavailable."""
        # Use the lane map only once the car is well inside the calibrated
        # patch. Near the far edge, a few pixels of box jitter become a low speed.
        if y2 < 0.76 * self.frame_h or y2 > 0.96 * self.frame_h:
            return None
        mapped = self._to_road_meters(cx, y2)
        if mapped is None:
            return None
        hist = self._meter_hist[track_id]
        if hist:
            jump = float(np.hypot(mapped[0] - hist[-1][1], mapped[1] - hist[-1][2]))
            # A fixed camera cannot move a car several meters in one frame.
            if jump > 2.4:
                hist.clear()
        hist.append((frame_idx, mapped[0], mapped[1]))
        if len(hist) < self.min_samples:
            return None
        dist_m = 0.0
        for i in range(1, len(hist)):
            _, x_a, y_a = hist[i - 1]
            _, x_b, y_b = hist[i]
            dist_m += float(np.hypot(x_b - x_a, y_b - y_a))
        df = hist[-1][0] - hist[0][0]
        if df <= 0:
            return None
        img = self._history.get(track_id)
        if img:
            dy = abs(img[-1][2] - img[0][2])
            far = img[-1][2] < (self.horizon_y + 0.20 * self.frame_h)
            # Same far-car hold as the width estimator: tiny vertical motion
            # near the horizon must not become a low lane speed.
            if far and dy < 10.0:
                return None
        dt = df / self.fps
        if dist_m < 0.15:
            return 0.0
        self.lane_speed_frames += 1
        return float(np.clip((dist_m / dt) * 3.6, 0.0, self.max_kmh))

    def _fuse_speeds(self, track_id: int, width_kmh: float, lane_kmh: float | None) -> float:
        """Keep the vehicle-width speed unless the lane map agrees with it."""
        if lane_kmh is None:
            self._lane_trust[track_id] = False
            return width_kmh
        if width_kmh <= 1.0 and lane_kmh <= 1.0:
            return 0.0
        gap = abs(lane_kmh - width_kmh)
        trusted = self._lane_trust.get(track_id, False)
        # Hysteresis stops the displayed speed from jumping when the two
        # estimates sit near the agreement limit.
        if trusted and gap <= 4.5:
            return 0.70 * width_kmh + 0.30 * lane_kmh
        if gap <= 2.0:
            self._lane_trust[track_id] = True
            return 0.70 * width_kmh + 0.30 * lane_kmh
        self._lane_trust[track_id] = False
        return width_kmh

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
