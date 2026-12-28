$ErrorActionPreference = "Stop"

Write-Host "`n[install] Creating conda env nanobanana (Python 3.11)..." -ForegroundColor Cyan
conda create -n nanobanana python=3.11 -y

Write-Host "`n[install] Activating env..." -ForegroundColor Cyan
conda activate nanobanana

Write-Host "`n[install] Installing PyTorch (CPU)..." -ForegroundColor Cyan
pip install torch torchvision torchaudio

Write-Host "`n[install] Installing project requirements..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "`n[install] Installing Segment Anything..." -ForegroundColor Cyan
pip install git+https://github.com/facebookresearch/segment-anything.git

Write-Host "`n[install] Running doctor..." -ForegroundColor Cyan
python tools/doctor.py

Write-Host "`n[install] Done." -ForegroundColor Green
