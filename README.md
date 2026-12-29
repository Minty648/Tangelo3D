
# Tangelo3D

Tangelo3D is a compositional single-image 3D scene reconstruction pipeline integrating depth estimation, segmentation, image inpainting and generative 3D modelling to reconstruct indoor environments.

## Important Note: World Labs Marble

The original Tangelo3D pipeline uses World Labs Marble for room geometry generation. World Labs has announced that Marble and its associated API will be discontinued on 8 January 2027.

The original Marble integration has been retained for research transparency and reproducibility of the evaluated implementation.

Users can bypass the Marble room generation stage using the `--skip-marble` command-line option.

Integration with alternative room generation services, including World Labs Atlas, has not yet been implemented.

## System Requirements

- Windows 10/11 (64-bit)
- NVIDIA GPU (8 GB+ VRAM recommended)
- CUDA-capable drivers installed
- Python 3.10
- 20–30 GB of free disk space

## 1. Installation Prerequisites

### a) Miniconda

Download and install [Miniconda](https://docs.conda.io/en/latest/miniconda.html).

Python 3.10 is required for the project environment.

### b) Blender 3.5.1

Download and install [Blender 3.5.1](https://download.blender.org/release/Blender3.5/).

Installation to the default location is recommended.

Configure the Blender executable path in `config/local.json` to match your installation.

### c) Git

Download and install [Git](https://git-scm.com/).

## 2. Clone the Repository

```bash
git clone https://github.com/Minty648/Tangelo3D.git
cd Tangelo3D
```

## 3. Create a Conda Environment

```bash
conda create -n Tangelo3D python=3.10 -y
conda activate Tangelo3D
```

## 4. Install Dependencies

### a) PyTorch (CUDA Version)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### b) Project Requirements

```bash
pip install -r requirements.txt
```

## 5. Download and Install the Required Models

### a) Segment Anything Model (SAM)

Official repository: [Segment Anything](https://github.com/facebookresearch/segment-anything).

Download the following checkpoint:

```text
sam_vit_h_4b8939.pth
```

Place it in:

```text
models/sam/sam_vit_h_4b8939.pth
```

### b) Depth Anything 3 (DA3 Large)

Official repository: [Depth Anything 3](https://github.com/ByteDance-Seed/depth-anything-3).

Clone the repository into the `deps` directory:

```bash
mkdir -p deps

git clone https://github.com/ByteDance-Seed/depth-anything-3.git deps/depth-anything-3
```

Check out the version used during development:

```bash
git -C deps/depth-anything-3 checkout d3a72690416dc88e1099183a0c3b2627ac3d67c4
```

Install the package:

```bash
pip install -e deps/depth-anything-3
```

DA3 is loaded automatically within the pipeline using:

```python
DepthAnything3.from_pretrained("depth-anything/DA3-LARGE")
```

No manual checkpoint placement is required. The model will be downloaded and cached automatically on first use.

### c) DINOv3

Official repository: [DINOv3](https://github.com/facebookresearch/dinov3).

Download or clone the official DINOv3 repository and place it in:

```text
models/dinov3/dinov3_official/
```

The directory should contain `hubconf.py`, for example:

```text
models/dinov3/dinov3_official/hubconf.py
```

Download the DINOv3 ViT-B/16 checkpoint:

```text
dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

Place it in:

```text
models/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

### d) Depth Pro (Windows)

Official repository: [Depth Pro](https://github.com/apple/ml-depth-pro).

A Windows-compatible implementation is available at [DepthPro-Windows-GPU](https://github.com/lattebyte/DepthPro-Windows-GPU).

Clone Depth Pro into the Tangelo3D repository root:

```bash
git clone https://github.com/apple/ml-depth-pro.git DepthPro
```

Install Depth Pro into the active environment:

```bash
pip install -e DepthPro
```

For Windows-specific installation requirements, refer to the Windows-compatible implementation linked above.

Download the Depth Pro checkpoint:

```text
depth_pro.pt
```

Place it in:

```text
checkpoints/depth_pro.pt
```

Ensure that the Depth Pro repository and checkpoint paths in `config/local.json` match your installation.

### e) CLIP (Automatic Download)

The segmentation pipeline uses OpenAI CLIP (`openai/clip-vit-base-patch32`) via Hugging Face.

The model is downloaded automatically on first use and cached locally. No manual checkpoint download or placement is required.

**Note:** An internet connection is required when downloading models for the first time.

## 6. Configure the Pipeline and API Keys

### a) Create a Local Configuration File

Copy the provided example configuration:

```bash
cp config/local.example.json config/local.json
```

Update the paths and settings in `config/local.json` to match your local installation.

### b) Configure API Keys

The pipeline integrates the following external services:

| Service | Purpose | Environment Variable |
|---|---|---|
| Meshy | Generative 3D object modelling | `MESHY_API_KEY` |
| Google Gemini | Image inpainting | `GEMINI_API_KEY` |
| World Labs Marble | Room geometry generation | `WLT_API_KEY` |

#### Git Bash

```bash
export MESHY_API_KEY="your_meshy_key_here"
export GEMINI_API_KEY="your_gemini_key_here"
export WLT_API_KEY="your_marble_key_here"
```

#### Windows PowerShell

```powershell
$env:MESHY_API_KEY = "your_meshy_key_here"
$env:GEMINI_API_KEY = "your_gemini_key_here"
$env:WLT_API_KEY = "your_marble_key_here"
```

Alternatively, Meshy and Marble API keys can be configured directly in `config/local.json`.

The Gemini environment variable name can be configured in `config/defaults.json`.

**Important:** Do not commit API keys or other credentials to version control. The `config/local.json` file is excluded from the repository through `.gitignore`.

External services may require separate accounts, API access and usage fees.

## 7. Start the Manual Review Server

From the Tangelo3D repository root, navigate to the `click_tool` directory:

```bash
cd click_tool
```

Start the server:

```bash
uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Keep this terminal running while using the pipeline.

## 8. Run Tangelo3D

Open a separate terminal, activate the Conda environment and navigate to the Tangelo3D repository root.

```bash
conda activate Tangelo3D
```

Run the main script with the path to your input image:

```bash
python main.py --image "D:/path/to/image/example.jpg"
```

To run the pipeline without Marble room generation:

```bash
python main.py --image "D:/path/to/image/example.jpg" --skip-marble
```

### Common Command-Line Options

| Option | Description |
|---|---|
| `--review` | Enable manual review at each step |
| `--no-review` | Run the pipeline automatically |
| `--skip-meshy` | Skip 3D object generation |
| `--skip-blender` | Skip Blender localisation |
| `--skip-marble` | Skip room geometry generation |
| `--from-step N` | Resume the pipeline from step N |

## Research Prototype

Tangelo3D is a research prototype developed to investigate the influence of depth estimation and camera calibration on compositional single-image 3D scene reconstruction.

The pipeline integrates several external models, libraries and services. Installation and execution may require adjustments depending on hardware, software versions and third-party API availability.

The repository includes evaluation scripts and oracle configurations used to investigate the influence of ground-truth depth and camera intrinsics on reconstruction performance.

## Third-Party Libraries

The Tangelo3D alignment tool includes the following third-party JavaScript libraries:

- [Three.js](https://github.com/mrdoob/three.js) (r124), including GLTFLoader and OrbitControls — MIT licence.
- [svd-js](https://github.com/danilosalvati/svd-js) (v1.1.1) — MIT licence.

The corresponding copyright and licence notices are provided in `click_tool/align_tool/vendor/`. These libraries remain subject to their respective original licences.
