"""Privacy-gated license-plate detection and OCR.

Plate text is read only after a confirmed violation (`trigger_ocr == 1`).
Non-violating vehicles are never sent to OCR.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PLATE_WEIGHTS = ROOT / "models" / "license_plate_yolov8n.pt"

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MIN_PLATE_LEN = 4
MAX_ATTEMPTS = 4
GOOD_CONF = 0.55


def _normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _looks_like_plate(text: str) -> bool:
    if len(text) < MIN_PLATE_LEN or len(text) > 12:
        return False
    has_digit = any(ch.isdigit() for ch in text)
    has_letter = any(ch.isalpha() for ch in text)
    return has_digit and (has_letter or len(text) >= 5)


class PlateReader:
    """Detect a plate inside a violating vehicle box and read it with EasyOCR."""

    def __init__(self, weights: Path = PLATE_WEIGHTS) -> None:
        self.weights = weights
        self._model: YOLO | None = None
        self._reader = None
        self._attempts: dict[int, int] = {}
        self.results: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        self._attempts.clear()
        self.results.clear()

    @property
    def available(self) -> bool:
        return self.weights.exists()

    def _load_model(self) -> YOLO | None:
        if self._model is None and self.weights.exists():
            self._model = YOLO(str(self.weights))
        return self._model

    def _load_reader(self):
        if self._reader is None:
            import easyocr
            import torch

            self._reader = easyocr.Reader(["en"], gpu=bool(torch.cuda.is_available()), verbose=False)
        return self._reader

    def needs_read(self, track_id: int) -> bool:
        current = self.results.get(track_id)
        if current and current.get("plate_text") and float(current.get("plate_conf") or 0) >= GOOD_CONF:
            return False
        return self._attempts.get(track_id, 0) < MAX_ATTEMPTS

    def text_for(self, track_id: int) -> str:
        item = self.results.get(track_id) or {}
        return str(item.get("plate_text") or "")

    def observe(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        vehicles: list[tuple[int, tuple[float, float, float, float]]],
        crop_dir: Path | None = None,
    ) -> None:
        """Read plates only for the given violating tracks."""
        pending = [(tid, box) for tid, box in vehicles if self.needs_read(tid)]
        if not pending:
            return
        model = self._load_model()
        if model is None:
            for tid, _ in pending:
                self.results.setdefault(
                    tid,
                    {"plate_text": "", "plate_conf": 0.0, "plate_frame": frame_idx, "plate_status": "no_model"},
                )
            return

        detections = model.predict(frame_bgr, conf=0.25, imgsz=1280, verbose=False)[0]
        plates: list[tuple[tuple[int, int, int, int], float]] = []
        if detections.boxes is not None:
            for box, conf in zip(detections.boxes.xyxy.cpu().numpy(), detections.boxes.conf.cpu().numpy()):
                plates.append((tuple(map(int, box)), float(conf)))

        for tid, xyxy in pending:
            self._attempts[tid] = self._attempts.get(tid, 0) + 1
            plate_box = self._plate_for_vehicle(xyxy, plates)
            if plate_box is None:
                self.results.setdefault(
                    tid,
                    {"plate_text": "", "plate_conf": 0.0, "plate_frame": frame_idx, "plate_status": "not_found"},
                )
                continue
            crop = self._crop(frame_bgr, plate_box)
            if crop is None:
                continue
            text, conf = self._read_crop(crop)
            prev = self.results.get(tid) or {}
            if text and conf >= float(prev.get("plate_conf") or 0):
                if crop_dir is not None:
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(crop_dir / f"track_{tid}.jpg"), crop)
                self.results[tid] = {
                    "plate_text": text,
                    "plate_conf": round(conf, 3),
                    "plate_frame": frame_idx,
                    "plate_status": "read",
                }
            elif tid not in self.results:
                self.results[tid] = {
                    "plate_text": "",
                    "plate_conf": 0.0,
                    "plate_frame": frame_idx,
                    "plate_status": "unreadable",
                }

    @staticmethod
    def _plate_for_vehicle(
        xyxy: tuple[float, float, float, float],
        plates: list[tuple[tuple[int, int, int, int], float]],
    ) -> tuple[int, int, int, int] | None:
        x1, y1, x2, y2 = xyxy
        best = None
        best_score = -1.0
        for (px1, py1, px2, py2), conf in plates:
            cx = 0.5 * (px1 + px2)
            cy = 0.5 * (py1 + py2)
            if cx < x1 or cx > x2 or cy < y1 or cy > y2:
                continue
            area = max(1, (px2 - px1) * (py2 - py1))
            score = conf + min(area / 4000.0, 0.3)
            if score > best_score:
                best_score = score
                best = (px1, py1, px2, py2)
        return best

    @staticmethod
    def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad_x = max(2, int(0.08 * (x2 - x1)))
        pad_y = max(2, int(0.18 * (y2 - y1)))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        if x2 - x1 < 8 or y2 - y1 < 6:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _read_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        reader = self._load_reader()
        h, w = crop_bgr.shape[:2]
        scale = max(3.0, 72.0 / max(h, 1))
        up = cv2.resize(crop_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

        best_text = ""
        best_conf = 0.0
        for image in (up, gray):
            reads = reader.readtext(image, detail=1, paragraph=False, allowlist=ALLOWLIST)
            if not reads:
                continue
            reads = sorted(reads, key=lambda item: item[0][0][0])
            joined = _normalize_plate("".join(item[1] for item in reads))
            conf = float(sum(item[2] for item in reads) / len(reads))
            if _looks_like_plate(joined) and conf > best_conf:
                best_text, best_conf = joined, conf
        return best_text, best_conf


def draw_plate_tag(
    frame_bgr: np.ndarray,
    xyxy: tuple[int, int, int, int],
    plate_text: str,
) -> None:
    """Draw the OCR plate under a violating vehicle."""
    if not plate_text:
        return
    x1, _, _, y2 = map(int, xyxy)
    label = f"PLATE {plate_text}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    h, w = frame_bgr.shape[:2]
    bx1 = max(2, min(x1, w - tw - 12))
    by1 = min(h - th - 10, y2 + 28)
    cv2.rectangle(frame_bgr, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), (20, 20, 20), -1)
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
