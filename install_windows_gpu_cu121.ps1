$ErrorActionPreference = "Stop"

Write-Host "`n[install] Creating conda env nanobanana (Python 3.11)..." -ForegroundColor Cyan
conda create -n objremove python=3.10 -y

Write-Host "`n[install] Activating env..." -ForegroundColor Cyan
conda activate objremove 

Write-Host "`n[install] Installing PyTorch (CUDA 12.1)..." -ForegroundColor Cyan
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

Write-Host "`n[install] Installing project requirements..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "`n[install] Installing Segment Anything..." -ForegroundColor Cyan
pip install git+https://github.com/facebookresearch/segment-anything.git

Write-Host "`n[install] Installing Depth Anything 3 (editable)..." -ForegroundColor Cyan
pip install -e "deps/depth-anything-3"

Write-Host "`n[install] Running doctor..." -ForegroundColor Cyan
python tools/doctor.py

Write-Host "`n[install] Done." -ForegroundColor Green
