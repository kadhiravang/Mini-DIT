# DDPM — Road Scene Generation for Autonomous Driving
### CS584 Final Project | Illinois Institute of Technology

Implements **Denoising Diffusion Probabilistic Models** (Ho et al., NeurIPS 2020)  
applied to **KITTI road scene generation** for autonomous driving data augmentation.

---

## Project Structure

```
ddpm_kitti/
├── noise_scheduler.py   # Forward & reverse diffusion process
├── unet.py              # U-Net noise prediction network
├── dataset.py           # KITTI road dataset loader
├── train.py             # Training loop
├── inference.py         # Image generation + visualization
├── evaluate.py          # FID, SSIM metrics
└── requirements.txt
```

---

## ⚠️  RTX 5070 Ti Setup (IMPORTANT — Do This First!)

The RTX 5070 Ti uses Blackwell architecture (sm_120) which requires
PyTorch nightly builds. Standard pip install will NOT work.

```bash
# Step 1: Install CUDA 12.8
# Download from: https://developer.nvidia.com/cuda-12-8-0-download-archive

# Step 2: Install PyTorch nightly with CUDA 12.8 support
pip install --pre torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu128

# Step 3: Verify GPU is working
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# Expected: True + NVIDIA GeForce RTX 5070 Ti

# Step 4: Install remaining dependencies
pip install -r requirements.txt
```

---

## Dataset Download

1. Go to: https://www.cvlibs.net/datasets/kitti/eval_road.php
2. Download **"base kit with left color images"** (~1.5GB)
3. Extract to: `data/kitti/`

Expected structure:
```
data/kitti/
└── training/
    └── image_2/
        ├── um_000000.png
        ├── um_000001.png
        └── ...
```

---

## Quick Start

### 1. Verify your setup
```bash
# Test dataset loading
python dataset.py

# Test U-Net forward pass (no data needed)
python unet.py
```

### 2. Train the model
```bash
# Start with 64x64 images to validate everything works
python train.py \
    --data_root data/kitti \
    --image_size 64 \
    --epochs 100 \
    --batch_size 16 \
    --use_amp

# Scale up to 128x128 for final results
python train.py \
    --data_root data/kitti \
    --image_size 128 \
    --epochs 200 \
    --batch_size 8 \
    --use_amp
```

### 3. Generate road scenes
```bash
python inference.py \
    --checkpoint checkpoints/ddpm_epoch_0100.pt \
    --num_samples 16 \
    --save_gif

# Outputs:
#   outputs/generated_grid.png         — Grid of new road scenes
#   outputs/denoising_progression.png  — Noise → road scene strip
#   outputs/real_vs_generated.png      — Side-by-side comparison
#   outputs/denoising.gif              — Animated GIF for presentation
```

### 4. Evaluate
```bash
python evaluate.py \
    --checkpoint checkpoints/ddpm_epoch_0100.pt \
    --data_root data/kitti \
    --num_samples 200

# Reports: FID Score + SSIM Score
```

---

## Training Tips

| Image Size | Batch Size | VRAM Usage | Training Time (per epoch) |
|------------|------------|------------|--------------------------|
| 64×64      | 16         | ~4GB       | ~2 min                   |
| 128×128    | 8          | ~8GB       | ~8 min                   |
| 256×256    | 4          | ~16GB      | ~30 min                  |

**Start at 64×64** to verify everything works, then scale up.  
Your RTX 5070 Ti has 16GB VRAM — 128×128 with batch_size=8 is the sweet spot.

---

## Expected Results

| Metric    | Good Score | Excellent Score |
|-----------|------------|-----------------|
| FID       | < 50       | < 20            |
| SSIM      | > 0.4      | > 0.6           |

---

## Key Paper

> **Ho, J., Jain, A., & Abbeel, P. (2020).**  
> *Denoising Diffusion Probabilistic Models.*  
> NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)

---

## References

- KITTI Dataset: Geiger et al., CVPR 2012
- U-Net: Ronneberger et al., MICCAI 2015
- Improved DDPM: Nichol & Dhariwal, ICML 2021
