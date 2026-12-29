# Tangelo3D
Tangelo3D: A compositional single-image 3D scene reconstruction pipeline integrating depth estimation, segmentation, image inpainting and generative 3D modelling to reconstruct indoor environments.
System Requirements:
Windows 10/11 (64-bit)
NVIDIA GPU (8GB+ VRAM recommended)
CUDA-capable drivers installed
Python 3.10
20-30GB Free Disk Space

1. Installation Prerequisites:
a) Install Miniconda: 
https://docs.conda.io/en/latest/miniconda.html
Python 3.1 preferred

b) Install Blender 3.5.1:
https://download.blender.org/release/Blender3.5/
Install to default location
Configure exe location in local.json line 14

c) Install Git
https://git-scm.com/


2. Clone the repository:
git clone <your-repo-url>
cd Tangelo3D

3. Create an environment
conda create -n Tangelo3D python=3.10 -y
conda activate Tangelo3D

4. Install dependancies:
a) Install pyTorch (CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

b)Install requirements
pip install -r requirements.txt

5. Download the required Models

a) SAM Checkpoint:
https://github.com/facebookresearch/segment-anything

Download:
sam_vit_h_4b8939.pth
Place it in:
models/sam/sam_vit_h_4b8939.pth


b) Depth Anything 3 (DA3 Large):
https://github.com/ByteDance-Seed/depth-anything-3
DA3 is loaded automatically in the code using:
DepthAnything3.from_pretrained("depth-anything/DA3-LARGE")
No manual DA3 checkpoint placement is required. The model will be downloaded/cached automatically on first use.

git clone https://github.com/ByteDance-Seed/depth-anything-3.git deps/depth-anything-3

git -C deps/depth-anything-3 checkout d3a72690416dc88e1099183a0c3b2627ac3d67c4

pip install -e deps/depth-anything-3


c) DINOv3:
Download or clone the official DINOv3 repository and place it here:
models/dinov3/dinov3_official/
The folder should contain hubconf.py, for example:
models/dinov3/dinov3_official/hubconf.py
Download the DINOv3 ViT-B/16 checkpoint:
dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
Place it here:
models/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth


c) DepthPro Winmdows
Clone DepthPro into the Repo Root 
git clone https://github.com/apple/ml-depth-pro.git DepthPro 
Install DepthPro into environment. Windows version: https://github.com/lattebyte/DepthPro-Windows-GPU
pip install 
-e DepthPro 
Place model depth_pro.pt in checkpoints

e) CLIP (Automatic Download)
The segmentation pipeline uses OpenAI CLIP (openai/clip-vit-base-patch32) via Hugging Face.
This model is downloaded automatically on first run and cached locally.
No manual download or setup is required.
Note: An internet connection is required the first time the script is executed.

6. Set Environmental Variables or place in config files:

export MESHY_API_KEY="your_meshy_key_here"
Or manually enter into local.json (in config) line 10

export GEMINI_API_KEY ="your_gemini_key_here"
or manually enter environtment name into defaults.json (in config) line 12

export WLT_API_KEY ="your_marble_key_here"
Or manually enter into local.json (in config) line 66

7.Navigate to the click_tool folder and start the server
cd click_tool
uvicorn server:app --reload --host 127.0.0.1 --port 8000

8. Run the main script to start the program
python main.py --image "Drive:/Path_to_image/example.jpg" 

Common options:
--review           Enable manual review at each step
--no-review        Fully automatic pipeline
--skip-meshy       Skip 3D generation
--skip-blender     Skip Blender localisation
--skip-marble      Skip room generation
--from-step N      Resume from step N