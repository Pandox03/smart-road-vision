@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Smart Road Vision — GPU UI setup + launch
echo ============================================
echo.

where py >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python launcher "py" not found. Install Python 3.12 and retry.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creating venv with Python 3.12...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Trying default Python...
    py -3 -m venv .venv
  )
) else (
  echo [1/4] venv already exists
)

call .\.venv\Scripts\activate.bat

echo [2/4] Upgrading pip...
python -m pip install --upgrade pip

echo [3/4] Installing CUDA PyTorch (cu124)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
  echo WARNING: CUDA torch install failed. Falling back to default torch.
  pip install torch torchvision
)

echo [4/4] Installing UI deps...
pip install -r requirements-ui-gpu.txt

echo.
echo --- GPU check ---
python -c "import torch; print('cuda=', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU - will use CPU')"
echo.

echo Starting UI on http://127.0.0.1:5005 ...
python web\app.py
pause
