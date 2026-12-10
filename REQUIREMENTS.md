# Smart Road Vision — Requirements & Technology Choices

This document lists every major dependency used in Phase 1, **why we chose it**, and **what we rejected instead**.

> **Environment**
> - Virtualenv: `.venv` (Python **3.12**)
> - Install: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
> - Locked versions: `requirements-lock.txt`
> - Machine note: no NVIDIA GPU detected → CPU PyTorch is fine for development; GPU optional later

---

## 1. Runtime choice

| Choice | Why | Not this |
|--------|-----|----------|
| **Python 3.12** | Best compatibility with PyTorch, Ultralytics, EasyOCR in 2026 | **Python 3.14** (default on this PC): too new, many CV wheels unstable/missing |
| **Virtualenv (`.venv`)** | Isolates project deps from system Python/Anaconda | Installing globally: breaks other projects |

---

## 2. Core detection stack

### `torch` + `torchvision`
**Role:** Deep-learning backend for YOLO training/inference.

**Why this**
- Industry standard for research + production CV
- Ultralytics YOLO depends on it
- Easy to switch CPU ↔ GPU later

**Not something else**
- **TensorFlow / Keras:** heavier for detection workflows; weaker Ultralytics ecosystem
- **ONNX Runtime only:** great for deploy, weak for training loop we need in Phase 1
- **JAX:** powerful, but less turnkey for YOLO student PFA

### `ultralytics` (YOLOv8 / YOLOv11)
**Role:** Object detection (vehicles, lane lines, license plates) + built-in tracking hooks.

**Why this**
- Fast to train with transfer learning
- Simple API (`train`, `val`, `predict`, `track`)
- Native support for ByteTrack / BoT-SORT
- Perfect for unlabeled → label → fine-tune workflow

**Not something else**
- **Detectron2 / Faster R-CNN:** strong but heavier setup, slower iteration for PFA timeline
- **MMDetection:** very powerful, steeper learning curve / config complexity
- **YOLO from scratch (darknet):** less maintainable for team project
- **Hugging Face DETR only:** good research models, less “video pipeline” convenience than Ultralytics

---

## 3. Video & image processing

### `opencv-python`
**Role:** Read/write videos, extract frames, draw boxes, geometry for lanes/violations.

**Why this**
- Standard for video I/O and visualization
- Needed for frame extraction before Label Studio annotation
- Useful for classical lane fallback if labels are sparse

**Not something else**
- **ffmpeg-python alone:** great for encode/decode, weak for per-frame CV drawing/geometry
- **imageio only:** lighter I/O, not a full CV toolbox
- **Pillow only:** images yes, video pipeline no

### `numpy`
**Role:** Arrays for boxes, trajectories, speed math.

**Why this**
- Foundation of almost every Python CV/ML library

**Not something else**
- Pure Python lists: too slow
- `cupy`: GPU arrays, unnecessary without CUDA setup now

### `Pillow`
**Role:** Image load/save helpers, OCR crop handling.

**Why this**
- Lightweight, compatible with EasyOCR / matplotlib

---

## 4. Tracking

### Ultralytics trackers + `lapx` + `scipy`
**Role:** Keep stable `track_id` per vehicle across frames (ByteTrack / BoT-SORT).

**Why this**
- Integrated into Ultralytics (`model.track(...)`)
- `lapx` solves assignment (Hungarian-like matching)
- `scipy` supports numerical / filtering utilities

**Not something else**
- **DeepSORT standalone repo:** extra glue code, more maintenance
- **Norfair only:** nice, but Ultralytics already includes strong trackers
- **SORT from scratch:** educational, but reinventing for no gain in Phase 1

---

## 5. OCR (conditional plate reading)

### `easyocr`
**Role:** Read plate characters **only after a violation is confirmed**.

**Why this**
- Simple Python API
- Works on CPU
- Good enough for Phase 1 plate text after crop
- Easy Windows install compared to some OCR stacks

**Not something else**
- **PaddleOCR:** often excellent accuracy, but heavier install/deps on Windows
- **Tesseract (`pytesseract`):** weaker on dirty/angled plates without heavy preprocessing
- **Commercial APIs (Google Vision, etc.):** cost + data leaving machine; bad for academic privacy story
- **Always-on OCR every frame:** violates our privacy rule (plate text only on violation)

---

## 6. Data, reports, configs

### `pandas`
**Role:** Build violation reports (CSV) and analyze events.

**Why this**
- Fast tabular export teachers expect
- Easy filtering of violations

**Not something else**
- Raw CSV module only: fine for tiny logs, weaker for analysis
- Database first (Postgres/SQLite app): overkill for Phase 1 offline demos

### `PyYAML`
**Role:** `dataset.yaml`, configs for classes/thresholds/violation rules.

**Why this**
- YOLO datasets use YAML natively

### `tqdm`
**Role:** Progress bars for frame extraction / long video runs.

### `matplotlib` + `seaborn`
**Role:** Training curves, mAP plots, qualitative figures for report/presentation.

**Why this**
- Standard academic plotting
- Seaborn makes cleaner statistical plots quickly

**Not something else**
- Plotly only: nice interactivity, less needed for static PFA figures
- TensorBoard only: useful later, not enough alone for report figures

---

## 7. Demo UI (optional but useful)

### `streamlit`
**Role:** Simple local demo: upload/select video → show detections/violations.

**Why this**
- Very fast to build a professor demo
- Pure Python, no React/frontend stack needed yet

**Not something else**
- **Gradio:** also good; Streamlit is slightly more “dashboard-like” for reports
- **Flask/FastAPI + custom HTML:** more flexible, much more time
- **Full web app now:** out of Phase 1 scope

---

## 8. Labeling tools (not pip-core, but required by process)

Our videos are **unlabeled**, so annotation is mandatory before training.

| Tool | Why | Not this |
|------|-----|----------|
| **Label Studio** (recommended) | Friendly UI, exports YOLO format, good for team | Drawing boxes in Paint / manual XML hell |
| **CVAT** (alternative) | Strong for video annotation | Heavier deploy than Label Studio for quick start |
| **Roboflow** (optional cloud) | Fast assistive labeling | Cloud upload may be sensitive depending on data policy |

> These are process tools. Core runtime stays in `requirements.txt`.

---

## 9. What we intentionally did NOT add yet

| Skipped now | Why later |
|-------------|-----------|
| CUDA / GPU wheels | No NVIDIA toolchain detected on this machine |
| Kafka / realtime camera streaming | Phase 1 is offline recorded videos |
| Mobile app / cloud backend | Out of PFA Phase 1 scope |
| Legal enforcement system | Research/demo pipeline only |
| Detectron2 + MMDet dual stack | One strong detector (YOLO) is enough |

---

## 10. How this maps to the architecture

```text
Unlabeled videos
   → OpenCV frame extraction
   → Label Studio annotation
   → YOLO dataset (PyYAML/pandas checks)
   → Ultralytics + Torch training → best.pt
   → Offline inference:
        YOLO detect → ByteTrack (lapx) → speed (numpy/opencv)
        → violation rules → EasyOCR only if violation
   → outputs: annotated MP4 + CSV/JSON (pandas) + Streamlit demo
```

---

## 11. Quick commands

```powershell
cd C:\Users\dell\Desktop\EMSI2026.2027\PFA
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch, ultralytics, cv2, easyocr; print('OK')"
```

---

## 12. Summary for Mme Karboub (30s)

We use **YOLO (Ultralytics) + PyTorch** for detection because it is the fastest path from unlabeled videos to a working model. **OpenCV** handles video/frames. **ByteTrack** keeps vehicle IDs over time for speed and violation logic. **EasyOCR** reads plates only after a violation. **Label Studio** is required because the provided videos are not labeled. **Streamlit** is optional for a clean demo. We avoided heavier frameworks (Detectron2, full backends, cloud OCR) to keep Phase 1 deliverable and privacy-safe.
