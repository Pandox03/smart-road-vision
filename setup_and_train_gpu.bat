@echo off
setlocal
cd /d "%~dp0"

echo =====================================================
echo  Smart Road Vision - GPU setup + YOLO11n fine-tune
echo =====================================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python launcher "py" not found. Install Python 3.12 first.
  pause
  exit /b 1
)

echo [1/5] Creating virtualenv .venv ...
py -3.12 -m venv .venv
if errorlevel 1 (
  echo Python 3.12 not found, trying default py ...
  py -m venv .venv
)

call .\.venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo [2/5] Installing CUDA PyTorch ...
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
  echo CUDA 12.4 wheel failed, trying cu121 ...
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)

echo.
echo [3/5] Installing project requirements ...
python -m pip install -r requirements-gpu.txt

echo.
echo [4/5] Checking GPU ...
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
if errorlevel 1 (
  echo ERROR: torch import failed.
  pause
  exit /b 1
)

echo.
echo [5/5] Starting training on GPU 0 ...
python scripts\train_yolo_gpu.py --data data\yolo\traffic_violation\data.yaml --epochs 50 --imgsz 640 --batch 16 --device 0
if errorlevel 1 (
  echo.
  echo Training failed. Retrying with smaller batch=8 ...
  python scripts\train_yolo_gpu.py --data data\yolo\traffic_violation\data.yaml --epochs 50 --imgsz 640 --batch 8 --device 0
)

echo.
echo DONE. Send this folder back to Imad:
echo   runs\detect\traffic_violation_yolo11n_gpu\weights\best.pt
echo.
pause
