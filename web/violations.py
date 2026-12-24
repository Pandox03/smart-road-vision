"""Numerical traffic-law table & violation engine (feeds privacy-gated OCR)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_LAWS_CSV = Path(__file__).resolve().parents[1] / "configs" / "traffic_laws.csv"

VEHICLE_CLASS_IDS: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 4,
    "truck": 5,
}

SPEED_SIGN_MAP: dict[str, int] = {
    "speed limit 20": 20,
    "speed limit 30": 30,
    "speed limit 40": 40,
    "speed limit 50": 50,
    "speed limit 60": 60,
    "speed limit 70": 70,
    "speed limit 80": 80,
    "speed limit 100": 100,
    "speed limit 120": 120,
}

TABLE_COLUMNS = [
    "frame_idx",
    "track_id",
    "vehicle_class_id",
    "speed_kmh",
    "speed_limit_kmh",
    "speed_excess_kmh",
    "crossed_solid_line",
    "crossed_dashed_line",
    "red_light_active",
    "no_overtaking_sign",
    "no_uturn_sign",
    "no_helmet_det",
    "illegal_overtaking_det",
    "is_violation",
    "violation_code",
    "trigger_ocr",
    "plate_text",
]


def _side_of_polyline(cx: float, y: float, pts: np.ndarray) -> float | None:
    """Return signed horizontal distance (cx - x_curve(y)) if y is within the curve span."""
    if len(pts) < 2:
        return None
    ys = pts[:, 1]
    xs = pts[:, 0]
    y_min, y_max = float(ys.min()), float(ys.max())
    if y < y_min or y > y_max:
        return None
    # Interpolate x on the curve at height y (pts are ordered top -> bottom)
    order = np.argsort(ys)
    x_on_line = float(np.interp(y, ys[order], xs[order]))
    return cx - x_on_line


class ViolationEngine:
    """
    Converts CV outputs (ByteTrack, speed, lanes, signs) into numerical rows,
    evaluates configs/traffic_laws.csv, and exports violations_table.csv.
    """

    def __init__(
        self,
        default_speed_limit_kmh: int = 80,
        laws_csv: Path = DEFAULT_LAWS_CSV,
    ) -> None:
        self.default_speed_limit_kmh = default_speed_limit_kmh
        self.active_speed_limit_kmh = default_speed_limit_kmh
        self.laws = self._load_laws(laws_csv)
        self.rows: list[dict[str, Any]] = []
        # track_id -> previous signed distance to nearest solid/dashed curve
        self._prev_solid_side: dict[int, float] = {}
        self._prev_dashed_side: dict[int, float] = {}
        # track_id -> confirmed violation summary
        self.confirmed_violations: dict[int, dict[str, Any]] = {}

    @staticmethod
    def _load_laws(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        laws: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                laws.append(
                    {
                        "violation_code": int(row["violation_code"]),
                        "law_name": row["law_name"],
                        "feature_column": row["feature_column"],
                        "operator": row["operator"].strip(),
                        "threshold": float(row["threshold"]),
                        "trigger_ocr": int(row["trigger_ocr"]),
                    }
                )
        return laws

    def update_scene_signs(self, detected_sign_names: list[str]) -> None:
        """Update active posted speed limit if a speed-limit sign is seen."""
        for name in detected_sign_names:
            if name in SPEED_SIGN_MAP:
                self.active_speed_limit_kmh = SPEED_SIGN_MAP[name]

    def _check_line_crossing(
        self,
        track_id: int,
        cx: float,
        y2: float,
        curves: list[np.ndarray],
        prev_map: dict[int, float],
    ) -> int:
        if not curves:
            return 0
        # Find nearest curve horizontally at y2
        best_dist: float | None = None
        for pts in curves:
            d = _side_of_polyline(cx, y2, pts)
            if d is None:
                continue
            if best_dist is None or abs(d) < abs(best_dist):
                best_dist = d
        if best_dist is None:
            return 0

        crossed = 0
        prev = prev_map.get(track_id)
        # Sign change close to the line (< 45 px) indicates an actual crossing
        if prev is not None and abs(prev) < 45 and abs(best_dist) < 45:
            if (prev < 0 and best_dist > 0) or (prev > 0 and best_dist < 0):
                crossed = 1
        prev_map[track_id] = best_dist
        return crossed

    def _evaluate_rules(self, row: dict[str, Any]) -> tuple[int, int, str, int]:
        """Return (is_violation, violation_code, law_name, trigger_ocr)."""
        for law in self.laws:
            val = float(row.get(law["feature_column"], 0))
            op = law["operator"]
            thr = law["threshold"]
            hit = (
                (op == ">" and val > thr)
                or (op == ">=" and val >= thr)
                or (op == "==" and val == thr)
                or (op == "<" and val < thr)
            )
            if hit:
                return 1, law["violation_code"], law["law_name"], law["trigger_ocr"]
        return 0, 0, "none", 0

    def evaluate_vehicle(
        self,
        frame_idx: int,
        track_id: int,
        vehicle_class: str,
        xyxy: tuple[float, float, float, float],
        speed_kmh: float | None,
        solid_curves: list[np.ndarray],
        dashed_curves: list[np.ndarray],
        active_signs: set[str],
    ) -> dict[str, Any]:
        """Build one numerical row for a tracked vehicle and evaluate traffic laws."""
        x1, _, x2, y2 = xyxy
        cx = 0.5 * (x1 + x2)
        spd = round(float(speed_kmh), 1) if speed_kmh is not None else 0.0
        limit = self.active_speed_limit_kmh
        excess = round(spd - limit, 1) if speed_kmh is not None else 0.0

        crossed_solid = self._check_line_crossing(track_id, cx, float(y2), solid_curves, self._prev_solid_side)
        crossed_dashed = self._check_line_crossing(track_id, cx, float(y2), dashed_curves, self._prev_dashed_side)

        red_light = 1 if ("red light" in active_signs and spd > 8.0) else 0
        no_overtaking = 1 if "no overtaking" in active_signs else 0
        no_uturn = 1 if "no u-turn" in active_signs else 0

        row: dict[str, Any] = {
            "frame_idx": int(frame_idx),
            "track_id": int(track_id),
            "vehicle_class_id": VEHICLE_CLASS_IDS.get(vehicle_class, -1),
            "speed_kmh": spd,
            "speed_limit_kmh": int(limit),
            "speed_excess_kmh": excess,
            "crossed_solid_line": crossed_solid,
            "crossed_dashed_line": crossed_dashed,
            "red_light_active": red_light,
            "no_overtaking_sign": no_overtaking,
            "no_uturn_sign": no_uturn,
            "no_helmet_det": 0,
            "illegal_overtaking_det": 0,
        }

        is_v, v_code, v_name, trig_ocr = self._evaluate_rules(row)
        row["is_violation"] = is_v
        row["violation_code"] = v_code
        row["trigger_ocr"] = trig_ocr
        row["plate_text"] = ""
        self.rows.append(row)

        if is_v == 1 and track_id not in self.confirmed_violations:
            self.confirmed_violations[track_id] = {
                "track_id": track_id,
                "vehicle_class": vehicle_class,
                "frame_idx": frame_idx,
                "violation_code": v_code,
                "law_name": v_name,
                "speed_kmh": spd,
                "speed_limit_kmh": limit,
                "trigger_ocr": trig_ocr,
                "plate_text": "",
                "plate_conf": 0.0,
                "plate_status": "pending",
            }
        return row

    def attach_plates(self, plate_results: dict[int, dict[str, Any]]) -> None:
        """Copy OCR results onto confirmed violations and their table rows."""
        for track_id, item in self.confirmed_violations.items():
            plate = plate_results.get(track_id) or {}
            item["plate_text"] = plate.get("plate_text") or ""
            item["plate_conf"] = float(plate.get("plate_conf") or 0.0)
            item["plate_status"] = plate.get("plate_status") or ("read" if item["plate_text"] else "unreadable")
        for row in self.rows:
            if int(row.get("trigger_ocr") or 0) != 1:
                row["plate_text"] = ""
                continue
            plate = plate_results.get(int(row["track_id"])) or {}
            row["plate_text"] = plate.get("plate_text") or ""

    def export_csv(self, out_path: Path) -> Path:
        """Write the numerical feature & violation table to CSV."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        return out_path


def draw_violation_tag(frame_bgr: np.ndarray, xyxy: tuple[int, int, int, int], law_name: str) -> None:
    """Draw a red VIOLATION banner above a violating vehicle."""
    x1, y1, _, _ = map(int, xyxy)
    label = f"VIOLATION: {law_name.upper()}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    bx1 = max(2, x1)
    by1 = max(2, y1 - th - 12)
    cv2.rectangle(frame_bgr, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), (20, 20, 220), -1)
    cv2.putText(
        frame_bgr,
        label,
        (bx1 + 5, by1 + th + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
