"""Classical lane-line detection (OpenCV) with vehicle masking, curved polyfit, and solid/dashed classification."""

from __future__ import annotations

import cv2
import numpy as np


def _roi_mask(shape_hw: tuple[int, int]) -> np.ndarray:
    """Bottom trapezoid covering the road surface."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    polygon = np.array(
        [
            [
                (int(0.18 * w), h - 1),
                (int(0.26 * w), int(0.50 * h)),
                (int(0.76 * w), int(0.50 * h)),
                (int(0.98 * w), h - 1),
            ]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, polygon, 255)
    return mask


def _vehicle_exclusion_mask(
    shape_hw: tuple[int, int],
    vehicle_boxes: list[tuple[int, int, int, int]] | None,
    pad: int = 10,
) -> np.ndarray:
    """Return 255 outside vehicles and 0 inside vehicle bounding boxes."""
    h, w = shape_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    if not vehicle_boxes:
        return mask
    for x1, y1, x2, y2 in vehicle_boxes:
        px1 = max(0, int(x1) - pad)
        py1 = max(0, int(y1) - pad)
        px2 = min(w - 1, int(x2) + pad)
        py2 = min(h - 1, int(y2) + pad)
        cv2.rectangle(mask, (px1, py1), (px2, py2), 0, -1)
    return mask


def _road_marking_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Extract thin bright white/yellow road markings on darker asphalt."""
    hls = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HLS)
    h_ch, l_ch, s_ch = cv2.split(hls)

    # White markings: bright, low saturation
    white = (l_ch >= 165) & (s_ch <= 95)
    # Yellow markings: yellow hue, moderate-high saturation & lightness
    yellow = (h_ch >= 14) & (h_ch <= 40) & (l_ch >= 95) & (s_ch >= 75)
    color_mask = np.where(white | yellow, 255, 0).astype(np.uint8)

    # Local contrast (top-hat): lane paint is brighter than nearby asphalt,
    # whereas large bright regions (sky, white walls) have low local contrast.
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (31, 31), 0)
    contrast = cv2.subtract(gray, blur)
    thin_bright = np.where(contrast >= 14, 255, 0).astype(np.uint8)

    combined = cv2.bitwise_and(color_mask, thin_bright)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=1)
    return combined


def _cluster_lines(
    segments: np.ndarray,
    h: int,
    w: int,
) -> list[list[tuple[float, float, float]]]:
    """
    Group collinear Hough segments into distinct lane-line candidates.
    Each item is (slope, x_bottom, length).
    """
    candidates: list[tuple[float, float, float]] = []
    y_bottom = h - 1

    for x1, y1, x2, y2 in segments:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 2:
            continue
        slope = dy / dx
        if abs(slope) < 0.35 or abs(slope) > 8.0:
            continue
        length = float(np.hypot(dx, dy))
        intercept = y1 - slope * x1
        x_bottom = (y_bottom - intercept) / slope
        if x_bottom < -0.5 * w or x_bottom > 1.5 * w:
            continue
        candidates.append((slope, x_bottom, length))

    candidates.sort(key=lambda item: item[1])
    clusters: list[list[tuple[float, float, float]]] = []
    x_tol = max(70.0, 0.09 * w)

    for slope, x_bot, length in candidates:
        placed = False
        for cluster in clusters:
            c_slope = float(np.median([c[0] for c in cluster]))
            c_xbot = float(np.median([c[1] for c in cluster]))
            same_sign = (slope < 0 and c_slope < 0) or (slope > 0 and c_slope > 0)
            if same_sign and abs(x_bot - c_xbot) <= x_tol and abs(slope - c_slope) <= max(0.8, 0.75 * abs(c_slope)):
                cluster.append((slope, x_bot, length))
                placed = True
                break
        if not placed:
            clusters.append([(slope, x_bot, length)])

    return clusters


def _fit_curved_polyline(
    masked_markings: np.ndarray,
    slope: float,
    x_bot: float,
    y_top: int,
    y_bottom: int,
    corridor: int = 32,
    n_points: int = 70,
) -> np.ndarray:
    """
    Fit a smooth 2nd-degree polynomial x(y) = a*y^2 + b*y + c to the actual
    road-marking pixels around the straight-line seed so curves are followed.
    """
    h, w = masked_markings.shape[:2]
    intercept = y_bottom - slope * x_bot

    # Find all marking pixels inside a corridor around the straight-line seed
    ys_all, xs_all = np.nonzero(masked_markings)
    if len(ys_all) > 0:
        in_y = (ys_all >= y_top) & (ys_all <= y_bottom)
        ys_sub = ys_all[in_y]
        xs_sub = xs_all[in_y]
        x_seed = (ys_sub - intercept) / slope
        in_corridor = np.abs(xs_sub - x_seed) <= corridor
        ys_pts = ys_sub[in_corridor]
        xs_pts = xs_sub[in_corridor]
    else:
        ys_pts = np.array([], dtype=np.int32)
        xs_pts = np.array([], dtype=np.int32)

    y_vals = np.linspace(y_top, y_bottom, n_points)

    if len(ys_pts) >= 40 and (int(ys_pts.max()) - int(ys_pts.min())) >= 45:
        try:
            coeffs = np.polyfit(ys_pts.astype(np.float64), xs_pts.astype(np.float64), 2)
            # Guard against extreme curvature overfitting
            if abs(coeffs[0]) < 2.5e-3:
                x_vals = np.polyval(coeffs, y_vals)
            else:
                coeffs1 = np.polyfit(ys_pts.astype(np.float64), xs_pts.astype(np.float64), 1)
                x_vals = np.polyval(coeffs1, y_vals)
        except Exception:  # noqa: BLE001
            x_vals = (y_vals - intercept) / slope
    else:
        x_vals = (y_vals - intercept) / slope

    pts = np.stack([np.round(x_vals), np.round(y_vals)], axis=1).astype(np.int32)
    # Keep points within reasonable horizontal bounds
    in_bounds = (pts[:, 0] >= -int(0.2 * w)) & (pts[:, 0] <= int(1.2 * w))
    return pts[in_bounds]


def _classify_polyline(
    marking_mask: np.ndarray,
    valid_mask: np.ndarray,
    pts: np.ndarray,
    band: int = 7,
) -> str | None:
    """
    Sample the road-marking mask along a curved polyline, ignoring pixels
    occluded by vehicles, and classify as 'solid', 'dashed', or None (noise).
    """
    if len(pts) < 15:
        return None
    h, w = marking_mask.shape[:2]

    hits: list[bool] = []
    for ix, iy in pts:
        if ix < 0 or ix >= w or iy < 0 or iy >= h:
            continue
        if valid_mask[iy, ix] == 0:
            continue
        x_lo = max(0, ix - band)
        x_hi = min(w, ix + band + 1)
        y_lo = max(0, iy - 2)
        y_hi = min(h, iy + 3)
        patch = marking_mask[y_lo:y_hi, x_lo:x_hi]
        hits.append(bool(np.any(patch > 0)))

    if len(hits) < 12:
        return None

    arr = np.array(hits, dtype=bool)
    coverage = float(arr.mean())
    if coverage < 0.12:
        return None

    smoothed = arr.copy()
    for i in range(1, len(smoothed) - 1):
        if smoothed[i - 1] and smoothed[i + 1]:
            smoothed[i] = True

    runs: list[int] = []
    cur = 0
    for val in smoothed:
        if val:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)

    max_run_ratio = (max(runs) / len(smoothed)) if runs else 0.0

    if coverage >= 0.56 or max_run_ratio >= 0.45:
        return "solid"
    return "dashed"


def _draw_dashed_polyline(
    img: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 5,
    dash_len: float = 22.0,
    gap_len: float = 16.0,
) -> None:
    """Draw a dashed curve following a polyline."""
    if len(pts) < 2:
        return
    accum = 0.0
    drawing = True
    seg_target = dash_len
    for i in range(len(pts) - 1):
        p1 = pts[i]
        p2 = pts[i + 1]
        d = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if drawing:
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thickness, cv2.LINE_AA)
        accum += d
        if accum >= seg_target:
            accum = 0.0
            drawing = not drawing
            seg_target = dash_len if drawing else gap_len


def _draw_legend(overlay: np.ndarray, n_solid: int, n_dashed: int) -> None:
    """Small legend in the bottom-left corner showing solid vs dashed lanes."""
    h, _ = overlay.shape[:2]
    x0, y0 = 16, max(16, h - 78)
    cv2.rectangle(overlay, (x0, y0), (x0 + 210, y0 + 62), (20, 24, 30), -1)
    cv2.rectangle(overlay, (x0, y0), (x0 + 210, y0 + 62), (80, 90, 105), 1)

    cv2.line(overlay, (x0 + 12, y0 + 20), (x0 + 52, y0 + 20), (0, 235, 90), 4, cv2.LINE_AA)
    cv2.putText(
        overlay,
        f"Solid ({n_solid})",
        (x0 + 62, y0 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )

    sample_pts = np.array([[x0 + 12, y0 + 44], [x0 + 24, y0 + 44], [x0 + 36, y0 + 44], [x0 + 52, y0 + 44]], dtype=np.int32)
    _draw_dashed_polyline(overlay, sample_pts, (0, 215, 255), thickness=4, dash_len=10.0, gap_len=6.0)
    cv2.putText(
        overlay,
        f"Dashed ({n_dashed})",
        (x0 + 62, y0 + 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )


def detect_lanes(
    frame_bgr: np.ndarray,
    vehicle_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Detect curved road lane lines while ignoring vehicles, and classify each line
    as 'solid' (continuous/attached) or 'dashed' (detached segments).

    Returns (overlay_bgr, stats) where stats has keys: total, solid, dashed.
    """
    h, w = frame_bgr.shape[:2]
    overlay = np.zeros_like(frame_bgr)

    roi = _roi_mask((h, w))
    valid = _vehicle_exclusion_mask((h, w), vehicle_boxes, pad=10)
    markings = _road_marking_mask(frame_bgr)
    masked = cv2.bitwise_and(markings, cv2.bitwise_and(roi, valid))

    edges = cv2.Canny(masked, 50, 150)
    segments = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=max(20, w // 35),
        maxLineGap=max(35, w // 18),
    )

    n_solid = 0
    n_dashed = 0
    solid_curves: list[np.ndarray] = []
    dashed_curves: list[np.ndarray] = []
    y_bottom = h - 1
    y_top = int(0.52 * h)

    if segments is not None:
        flat = segments.reshape(-1, 4)
        clusters = _cluster_lines(flat, h, w)

        for cluster in clusters:
            total_len = sum(c[2] for c in cluster)
            if total_len < max(35, w // 25):
                continue
            slope = float(np.median([c[0] for c in cluster]))
            x_bot = float(np.median([c[1] for c in cluster]))
            if abs(slope) < 1e-3:
                continue

            pts = _fit_curved_polyline(masked, slope, x_bot, y_top, y_bottom)
            line_type = _classify_polyline(markings, valid, pts)
            if line_type == "solid":
                cv2.polylines(overlay, [pts], False, (0, 235, 90), 6, cv2.LINE_AA)
                solid_curves.append(pts)
                n_solid += 1
            elif line_type == "dashed":
                _draw_dashed_polyline(overlay, pts, (0, 215, 255), thickness=5)
                dashed_curves.append(pts)
                n_dashed += 1

    if n_solid > 0 or n_dashed > 0:
        _draw_legend(overlay, n_solid, n_dashed)

    stats = {
        "total": n_solid + n_dashed,
        "solid": n_solid,
        "dashed": n_dashed,
        "solid_curves": solid_curves,
        "dashed_curves": dashed_curves,
    }
    return overlay, stats


def draw_lanes(frame_bgr: np.ndarray, lane_overlay: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    """Blend lane overlay onto an annotated frame."""
    if lane_overlay is None:
        return frame_bgr
    mask = np.any(lane_overlay > 0, axis=2)
    out = frame_bgr.copy()
    out[mask] = cv2.addWeighted(frame_bgr, 1 - alpha, lane_overlay, alpha, 0)[mask]
    return out
