# Smart Road Vision — GPU Training Pack (for friend)

**Goal:** Fine-tune **YOLO11n** on the Traffic Violation dataset using your **NVIDIA RTX A3000**.

**Send back to Imad:**  
`runs/detect/traffic_violation_yolo11n_gpu/weights/best.pt`  
(and if possible `results.png`, `results.csv`, `confusion_matrix.png`)

---

## 0) What is in this package

- `data/yolo/traffic_violation/` — labeled YOLO dataset (train/val)
- `configs/data_traffic_violation.yaml` — dataset config
- `scripts/train_yolo_gpu.py` — GPU training script
- `requirements-gpu.txt` — Python deps
- `setup_and_train_gpu.bat` — one-click setup + train (Windows)

---

## 1) Requirements on your laptop

- Windows 10/11
- NVIDIA RTX A3000 (or any CUDA NVIDIA GPU)
- Recent **NVIDIA Game Ready / Studio driver**
- **Python 3.10, 3.11, or 3.12** (recommended: 3.12)
- ~5–10 GB free disk

Check GPU:
```bat
nvidia-smi
```

---

## 2) Quick start (recommended)

1. Unzip this folder anywhere, e.g. `Desktop\PFA_GPU_TRAIN`
2. Double-click **`setup_and_train_gpu.bat`**
3. Wait until training finishes
4. Zip and send back the `runs\detect\traffic_violation_yolo11n_gpu\` folder (or at least `weights\best.pt`)

---

## 3) Manual setup (if bat fails)

Open PowerShell in this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install CUDA PyTorch (NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install project deps
pip install -r requirements-gpu.txt

# Verify GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

# Train
python scripts\train_yolo_gpu.py --epochs 50 --imgsz 640 --batch 16 --device 0
```

If VRAM error (out of memory), lower batch:
```powershell
python scripts\train_yolo_gpu.py --epochs 50 --imgsz 640 --batch 8 --device 0
```

Resume if interrupted:
```powershell
python scripts\train_yolo_gpu.py --resume --name traffic_violation_yolo11n_gpu
```

---

## 4) Default training settings (A3000)

| Setting | Value |
|---------|-------|
| Model | YOLO11n (`yolo11n.pt`) |
| Epochs | 50 |
| Image size | 640 |
| Batch | 16 |
| Device | GPU 0 |

Expected time on A3000: much faster than CPU (often around **under 1–3 hours**, depends on thermals/power mode).

---

## 5) Output location

```text
runs/detect/traffic_violation_yolo11n_gpu/
  weights/best.pt      ← MOST IMPORTANT
  weights/last.pt
  results.png
  results.csv
  confusion_matrix*.png
```

---

## 6) Do NOT send

- `.venv/` (huge, machine-specific)
- full raw duplicates

Only send training outputs (especially `best.pt`).

---

Thanks! — Imad / Zakaria PFA Smart Road Vision
