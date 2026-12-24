# Smart Road Vision — GPU UI Pack (ByteTrack)

Run the **Flask web UI** with:
- **YOLO11n (COCO)** → cars / trucks / buses / motorcycles / persons
- **Fine-tuned traffic model** → signs / lights
- **ByteTrack** → stable vehicle IDs across frames (`car #3` stays `#3`)
- **Plate OCR** → EasyOCR only after a confirmed violation
- **Auto GPU** → uses CUDA when available, else CPU

---

## What’s inside

| Path | Purpose |
|------|---------|
| `web/` | Flask UI (ByteTrack + hybrid detectors) |
| `yolo11n.pt` | COCO vehicle detector |
| `models/best_traffic_violation_yolo11n.pt` | Fine-tuned signs/lights model |
| `models/license_plate_yolov8n.pt` | License-plate detector used before OCR |
| `data/sample_videos/` | Test clips (Pexels highway + short demos) |
| `setup_and_run_ui_gpu.bat` | One-click setup + launch |
| `requirements-ui-gpu.txt` | Python deps (after CUDA torch) |

---

## Requirements

- Windows 10/11
- NVIDIA GPU + recent driver (`nvidia-smi` works)
- **Python 3.10–3.12** (3.12 recommended)
- ~3–5 GB free disk for venv + deps

---

## Quick start

1. Unzip anywhere, e.g. `Desktop\PFA_SmartRoadVision_GPU_UI`
2. Double-click **`setup_and_run_ui_gpu.bat`**
3. Wait for install (first time only)
4. Open **http://127.0.0.1:5005**
5. Upload a video (try `data\sample_videos\pexels_traffic_5s.mp4`)

Startup log should show something like:
```
Device:   0
GPU:      NVIDIA RTX A3000 Laptop GPU
Tracking: ByteTrack on vehicles
```

---

## Manual setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-ui-gpu.txt
python web\app.py
```

---

## Tips

- **Stride = 1** → best tracking IDs (slightly slower)
- **Stride = 2–3** → faster preview
- Full `pexels_traffic.mp4` (~60s) is fine on GPU; on CPU prefer the `_5s` clip
- Health check: http://127.0.0.1:5005/api/health

---

## Project

EMSI PFA — Smart Road Vision  
Imad GUIDOUH · Zakaria BEJGANA  
Encadrante: Mme Karboub KAOUTAR
