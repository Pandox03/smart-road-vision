"""Smart Road Vision — Flask UI with ByteTrack + hybrid detectors."""

from __future__ import annotations

import threading
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from ultralytics import YOLO

from lanes import detect_lanes, draw_lanes
from plates import PlateReader, draw_plate_tag
from speed import SpeedEstimator, draw_speed_badge
from violations import ViolationEngine, draw_violation_tag

ROOT = Path(__file__).resolve().parents[1]
# COCO vehicle model works on real dashcam/highway clips.
VEHICLE_WEIGHTS = ROOT / "yolo11n.pt"
# Fine-tuned model is strong on dataset-style traffic signs / lights.
SIGN_WEIGHTS = ROOT / "models" / "best_traffic_violation_yolo11n.pt"
PLATE_WEIGHTS = ROOT / "models" / "license_plate_yolov8n.pt"
RUNS = ROOT / "outputs" / "web_runs"
RUNS.mkdir(parents=True, exist_ok=True)

BUILD_ID = "far-speed-guard-20261224"


def _patch_lap_fallback() -> None:
    """Fallback to SciPy linear_sum_assignment if Windows Smart App Control blocks _lapjv.pyd."""
    try:
        import lap

        _ = lap.lapjv  # triggers lazy DLL load
    except Exception:  # noqa: BLE001
        try:
            from ultralytics.trackers.utils import matching

            _orig = matching.linear_assignment

            def _safe_linear_assignment(cost_matrix, thresh, use_lap=True):
                return _orig(cost_matrix, thresh, use_lap=False)

            matching.linear_assignment = _safe_linear_assignment
            print("Note: _lapjv DLL blocked by OS policy — using SciPy fallback for ByteTrack")
        except Exception:  # noqa: BLE001
            pass


_patch_lap_fallback()

# COCO class ids we care about for road traffic
COCO_ROAD_CLASSES = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
# Fine-tuned sign/light classes (skip person/car/... — COCO handles those better)
SIGN_CLASSES = list(range(5, 23))  # red light … no u-turn

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)

_vehicle_model: YOLO | None = None
_sign_model: YOLO | None = None
_plate_reader: PlateReader | None = None
_model_lock = threading.Lock()
_infer_device: str | int | None = None


def get_device() -> str | int:
    """Use CUDA GPU when available, else CPU."""
    global _infer_device
    if _infer_device is not None:
        return _infer_device
    try:
        import torch

        if torch.cuda.is_available():
            _infer_device = 0
            return _infer_device
    except Exception:  # noqa: BLE001
        pass
    _infer_device = "cpu"
    return _infer_device


def get_vehicle_model() -> YOLO:
    global _vehicle_model
    if _vehicle_model is None:
        if not VEHICLE_WEIGHTS.exists():
            # Ultralytics will download if missing when given the name
            _vehicle_model = YOLO("yolo11n.pt")
        else:
            _vehicle_model = YOLO(str(VEHICLE_WEIGHTS))
    return _vehicle_model


def get_sign_model() -> YOLO | None:
    global _sign_model
    if _sign_model is None:
        if not SIGN_WEIGHTS.exists():
            return None
        _sign_model = YOLO(str(SIGN_WEIGHTS))
    return _sign_model


def get_plate_reader() -> PlateReader:
    global _plate_reader
    if _plate_reader is None:
        _plate_reader = PlateReader(PLATE_WEIGHTS)
    return _plate_reader


def reset_trackers(model: YOLO) -> None:
    """Clear ByteTrack state so each uploaded video starts fresh IDs."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None and hasattr(predictor, "trackers"):
        predictor.trackers = []


def even_size(frame: np.ndarray) -> np.ndarray:
    """H.264 needs even width/height."""
    h, w = frame.shape[:2]
    nw, nh = w - (w % 2), h - (h % 2)
    if nw != w or nh != h:
        return frame[:nh, :nw]
    return frame


def write_browser_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float) -> None:
    """Write Chrome-playable H.264 MP4 via bundled ffmpeg."""
    if not frames_bgr:
        raise RuntimeError("No frames to write")
    rgb_frames = [cv2.cvtColor(even_size(f), cv2.COLOR_BGR2RGB) for f in frames_bgr]
    imageio.mimwrite(
        out_path,
        rgb_frames,
        fps=max(fps, 1.0),
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    )


def overlay_sign_boxes(frame: np.ndarray, result) -> np.ndarray:
    """Draw fine-tuned sign/light boxes on top of the vehicle-tracked frame."""
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return frame
    out = frame.copy()
    names = result.names
    for b in result.boxes:
        cls_id = int(b.cls.item())
        if cls_id not in SIGN_CLASSES:
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        conf = float(b.conf.item())
        label = f"{names[cls_id]} {conf:.2f}"
        color = (40, 180, 120)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


@app.errorhandler(Exception)
def handle_unexpected_error(exc: Exception):
    """Always return JSON for /api/* errors instead of an HTML 500 page."""
    if request.path.startswith("/api/"):
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    raise exc


@app.get("/")
def index():
    return render_template("index.html", build_id=BUILD_ID)


@app.get("/api/health")
def health():
    device = get_device()
    gpu_name = None
    try:
        import torch

        if device != "cpu" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return jsonify(
        {
            "ok": True,
            "build_id": BUILD_ID,
            "device": device,
            "gpu_name": gpu_name,
            "vehicle_weights": str(VEHICLE_WEIGHTS.name),
            "sign_weights": str(SIGN_WEIGHTS.name) if SIGN_WEIGHTS.exists() else None,
            "plate_weights": str(PLATE_WEIGHTS.name) if PLATE_WEIGHTS.exists() else None,
            "ocr": "easyocr-after-violation",
            "lanes": "opencv-canny-hough",
        }
    )


@app.get("/outputs/<run_id>/<path:filename>")
def serve_output(run_id: str, filename: str):
    folder = RUNS / run_id
    return send_from_directory(folder, filename, conditional=True)


@app.post("/api/detect")
def detect():
    if "video" not in request.files:
        return jsonify({"error": "No video uploaded"}), 400

    video = request.files["video"]
    if not video.filename:
        return jsonify({"error": "Empty filename"}), 400

    try:
        conf = float(request.form.get("conf", 0.25))
        vid_stride = max(int(request.form.get("vid_stride", 1)), 1)
    except ValueError:
        return jsonify({"error": "Invalid parameters"}), 400

    run_id = uuid.uuid4().hex[:10]
    run_dir = RUNS / run_id
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    plates_dir = run_dir / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(video.filename).suffix.lower() or ".mp4"
    input_path = run_dir / f"input{suffix}"
    video.save(input_path)

    try:
        vehicle_model = get_vehicle_model()
        sign_model = get_sign_model()
        plate_reader = get_plate_reader()
        plate_reader.reset()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return jsonify({"error": "Could not open video"}), 400

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    out_fps = max(fps / vid_stride, 1.0)

    class_counts: Counter[str] = Counter()
    track_meta: dict[int, dict] = {}
    track_frames: dict[int, int] = defaultdict(int)
    previews: list[dict] = []
    annotated_frames: list[np.ndarray] = []
    frame_idx = 0
    processed = 0
    frames_with_det = 0
    frames_with_lanes = 0
    solid_line_hits = 0
    dashed_line_hits = 0
    speed_est = SpeedEstimator(fps=fps, vid_stride=vid_stride)
    violation_engine = ViolationEngine(default_speed_limit_kmh=80)

    with _model_lock:
        reset_trackers(vehicle_model)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % vid_stride != 0:
                frame_idx += 1
                continue

            if frame_idx == 0 or processed == 0:
                speed_est.set_frame_size(frame.shape[1], frame.shape[0])

            device = get_device()
            # Vehicles: COCO YOLO11n + ByteTrack (stable IDs on real road video)
            result = vehicle_model.track(
                source=frame,
                conf=conf,
                imgsz=640,
                device=device,
                persist=True,
                tracker="bytetrack.yaml",
                classes=COCO_ROAD_CLASSES,
                verbose=False,
            )[0]
            plotted = result.plot()

            # Signs/lights: fine-tuned model (domain-specific), no tracking needed
            active_signs: set[str] = set()
            if sign_model is not None:
                sign_result = sign_model.predict(
                    source=frame,
                    conf=max(conf, 0.35),
                    imgsz=640,
                    device=device,
                    classes=SIGN_CLASSES,
                    verbose=False,
                )[0]
                plotted = overlay_sign_boxes(plotted, sign_result)
                if sign_result.boxes is not None:
                    for b in sign_result.boxes:
                        cls_id = int(b.cls.item())
                        if cls_id in SIGN_CLASSES:
                            sname = sign_result.names[cls_id]
                            class_counts[sname] += 1
                            active_signs.add(sname)
            violation_engine.update_scene_signs(list(active_signs))

            # Lane lines: OpenCV with vehicle masking + solid vs dashed classification
            vehicle_boxes: list[tuple[int, int, int, int]] = []
            if result.boxes is not None and len(result.boxes):
                for xyxy in result.boxes.xyxy.cpu().numpy():
                    vehicle_boxes.append(tuple(map(int, xyxy)))

            lane_overlay, lane_stats = detect_lanes(frame, vehicle_boxes=vehicle_boxes)
            speed_est.set_lane_curves(
                list(lane_stats.get("solid_curves", [])) + list(lane_stats.get("dashed_curves", [])),
                vehicle_boxes=vehicle_boxes,
            )
            plotted = draw_lanes(plotted, lane_overlay)
            if lane_stats["total"] > 0:
                frames_with_lanes += 1
                solid_line_hits += lane_stats["solid"]
                dashed_line_hits += lane_stats["dashed"]

            nbox = 0 if result.boxes is None else len(result.boxes)
            ids = None
            if result.boxes is not None and result.boxes.id is not None:
                ids = result.boxes.id.cpu().numpy().astype(int)

            frame_has_violation = False
            violating_now: list[tuple[int, tuple[float, float, float, float], str]] = []
            if nbox:
                frames_with_det += 1
                xyxys = result.boxes.xyxy.cpu().numpy()
                for i, b in enumerate(result.boxes):
                    cls_id = int(b.cls.item())
                    name = result.names[cls_id]
                    class_counts[name] += 1
                    if ids is not None and i < len(ids):
                        tid = int(ids[i])
                        track_frames[tid] += 1
                        if tid not in track_meta:
                            track_meta[tid] = {"id": tid, "class": name}
                        xyxy = tuple(float(v) for v in xyxys[i])
                        spd = speed_est.update(tid, name, xyxy, frame_idx)
                        v_row = violation_engine.evaluate_vehicle(
                            frame_idx=frame_idx,
                            track_id=tid,
                            vehicle_class=name,
                            xyxy=xyxy,
                            speed_kmh=spd,
                            solid_curves=lane_stats.get("solid_curves", []),
                            dashed_curves=lane_stats.get("dashed_curves", []),
                            active_signs=active_signs,
                        )
                        draw_speed_badge(
                            plotted,
                            tuple(map(int, xyxy)),
                            spd,
                            limit_kmh=violation_engine.active_speed_limit_kmh,
                        )
                        if v_row["is_violation"] == 1:
                            frame_has_violation = True
                            law_label = violation_engine.confirmed_violations.get(tid, {}).get("law_name", "law")
                            violating_now.append((tid, xyxy, law_label))

                # OCR only after a confirmed violation on this frame.
                ocr_targets = [
                    (tid, xyxy)
                    for tid, xyxy, _ in violating_now
                    if violation_engine.confirmed_violations.get(tid, {}).get("trigger_ocr") == 1
                ]
                if ocr_targets:
                    plate_reader.observe(frame, frame_idx, ocr_targets, plates_dir)
                for tid, xyxy, law_label in violating_now:
                    draw_violation_tag(plotted, tuple(map(int, xyxy)), law_label)
                    draw_plate_tag(plotted, tuple(map(int, xyxy)), plate_reader.text_for(tid))

                early_preview = len(previews) < 8
                violation_previews = sum(1 for p in previews if p.get("violation"))
                if early_preview or (frame_has_violation and violation_previews < 4):
                    preview_name = f"frame_{frame_idx:05d}.jpg"
                    cv2.imwrite(str(frames_dir / preview_name), plotted)
                    active_ids = [int(x) for x in ids.tolist()] if ids is not None else []
                    previews.append(
                        {
                            "frame_index": frame_idx,
                            "detections": nbox,
                            "track_ids": active_ids,
                            "violation": frame_has_violation,
                            "url": url_for(
                                "serve_output",
                                run_id=run_id,
                                filename=f"frames/{preview_name}",
                            ),
                        }
                    )

            annotated_frames.append(plotted)
            processed += 1
            frame_idx += 1

        reset_trackers(vehicle_model)

    cap.release()

    out_path = run_dir / "annotated.mp4"
    violation_engine.attach_plates(plate_reader.results)
    csv_path = violation_engine.export_csv(run_dir / "violations_table.csv")
    try:
        write_browser_mp4(annotated_frames, out_path, out_fps)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not encode video: {exc}"}), 500

    tracks = []
    for tid, meta in sorted(track_meta.items(), key=lambda x: x[0]):
        spd_summary = speed_est.track_summary(tid)
        confirmed = violation_engine.confirmed_violations.get(tid)
        tracks.append(
            {
                "id": tid,
                "class": meta["class"],
                "frames_seen": int(track_frames[tid]),
                "avg_speed_kmh": spd_summary["avg_speed_kmh"],
                "max_speed_kmh": spd_summary["max_speed_kmh"],
                "label": f"{meta['class']} #{tid}",
                "violation": confirmed["law_name"] if confirmed else None,
                "plate_text": (confirmed or {}).get("plate_text") or "",
            }
        )

    classes = [{"name": k, "count": v} for k, v in class_counts.most_common()]
    return jsonify(
        {
            "run_id": run_id,
            "build_id": BUILD_ID,
            "detector": "yolo11n-coco vehicles + fine-tuned signs + opencv lanes",
            "device": get_device(),
            "processed": processed,
            "frames_with_det": frames_with_det,
            "frames_with_lanes": frames_with_lanes,
            "solid_line_hits": solid_line_hits,
            "dashed_line_hits": dashed_line_hits,
            "total_detections": int(sum(class_counts.values())),
            "unique_tracks": len(tracks),
            "tracks": tracks,
            "classes": classes,
            "previews": previews,
            "video_url": url_for("serve_output", run_id=run_id, filename="annotated.mp4"),
            "csv_url": url_for("serve_output", run_id=run_id, filename=csv_path.name),
            "violations_count": len(violation_engine.confirmed_violations),
            "violations": [
                {
                    **item,
                    "plate_url": (
                        url_for("serve_output", run_id=run_id, filename=f"plates/track_{item['track_id']}.jpg")
                        if (plates_dir / f"track_{item['track_id']}.jpg").exists()
                        else None
                    ),
                }
                for item in violation_engine.confirmed_violations.values()
            ],
            "table_rows": len(violation_engine.rows),
            "download_name": f"tracked_{Path(video.filename).stem}.mp4",
            "tracking": True,
            "lanes": True,
        }
    )


if __name__ == "__main__":
    device = get_device()
    print(f"Smart Road Vision UI → http://127.0.0.1:5005  [{BUILD_ID}]")
    print(f"Device:   {device}")
    if device != "cpu":
        try:
            import torch

            print(f"GPU:      {torch.cuda.get_device_name(0)}")
        except Exception:  # noqa: BLE001
            pass
    print(f"Vehicles: {VEHICLE_WEIGHTS.name} (COCO)")
    print(f"Signs:    {SIGN_WEIGHTS.name if SIGN_WEIGHTS.exists() else 'none'}")
    print("Tracking: ByteTrack on vehicles")
    print("Lanes:    OpenCV Canny + Hough")
    print("OCR:      EasyOCR after confirmed violation only")
    app.run(host="127.0.0.1", port=5005, debug=False, threaded=True)
