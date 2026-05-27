# DiT — Diffusion Transformers · CS584 S26

Implementation of **Scalable Diffusion Models with Transformers** (Peebles & Xie, ICCV 2023) in PyTorch.

**Team:** Kadhiravan Gopal (A20603022) · Nithiyashree Gnanavelu (A20609622)  
**Course:** CS584 Machine Learning · Illinois Institute of Technology · Spring 2026

---

## What this project does

We implement the DiT architecture from scratch and run three experiments:

| Experiment | Dataset | Status | Key result |
|---|---|---|---|
| DDPM U-Net baseline | BDD100K 64×64 | Done | FID 479 — pixel space fails |
| Latent DiT | BDD100K 64×64 | Done | Epoch 322 best — night driving colors visible |
| Class-conditional DiT | MNIST 28×28 | Done ✅ | All 10 digits clearly recognizable |
| Paper-exact Latent DiT | CIFAR-10 | In progress | Correct color distributions, needs more training |

---

## Project structure

```
ddpm_kitti/
│
├── Core architecture
│   ├── dit.py                    ← Paper-exact DiT (fixed sinusoidal pos embed)
│   ├── dit_conditional.py        ← Class-conditional DiT for MNIST
│   ├── noise_scheduler.py        ← DDPM forward/reverse, cosine schedule
│   ├── unet.py                   ← U-Net baseline (Phase 1)
│   └── vae_utils.py              ← SD VAE encode/decode helpers
│
├── Datasets
│   ├── dataset.py                ← BDD100K + KITTI loaders
│   └── data/
│       ├── mnist/                ← auto-downloaded
│       ├── cifar10/              ← auto-downloaded
│       ├── bdd100k/              ← manual download (see below)
│       └── cifar10_latents/      ← pre-encoded latent cache (auto-generated)
│
├── Training
│   ├── train.py                  ← BDD100K pixel-space training
│   ├── train_mnist.py            ← MNIST class-conditional DiT
│   ├── train_cifar.py            ← CIFAR-10 pixel-space DiT
│   └── train_cifar_latent.py     ← Paper-exact latent DiT on CIFAR-10 ← START HERE
│
├── Inference
│   ├── inference.py              ← BDD100K generation
│   ├── inference_mnist.py        ← MNIST generation with CFG + DDIM
│   ├── inference_cifar.py        ← CIFAR-10 pixel-space generation
│   ├── inference_cifar_latent.py ← Paper-exact CIFAR-10 generation ← START HERE
│   └── inference_compare.py      ← MNIST vs BDD100K comparison figure
│
├── Evaluation
│   ├── evaluate.py               ← FID + SSIM metrics
│   └── patch_checkpoint.py       ← utility to fix old checkpoints
│
└── Checkpoints (not in zip — too large)
    ├── checkpoints/              ← BDD100K pixel-space
    ├── checkpoints_dit_bdd/      ← BDD100K latent
    ├── checkpoints_mnist/        ← MNIST best (310 epochs)
    └── checkpoints_cifar_latent/ ← CIFAR-10 latent (in progress)
```

---

## Setup

### Requirements

```bash
# Python 3.10+
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate
pip install matplotlib scikit-image pytorch-fid imageio
```

### Hardware

| GPU | Notes |
|---|---|
| RTX 5070 Ti 12GB (laptop) | Main development GPU — Windows, no torch.compile |
| A100 40GB (Colab) | Used for BDD100K latent training |

**Windows note:** `torch.compile` requires Triton which is not available on Windows. The code automatically detects the platform and skips compilation.

---

## Quickstart

### Option A — Run MNIST (fastest, proves architecture works)

```bash
# Train — downloads MNIST automatically, ~2 hours on RTX 5070 Ti
python train_mnist.py

# Generate digits with CFG + DDIM
python inference_mnist.py --cfg_scale 3.0

# With comparison figure
python inference_mnist.py --compare
```

Outputs: `outputs_mnist/digits_cfg3.0_ddim50.png`

### Option B — Run paper-exact CIFAR-10 latent DiT

```bash
# Step 1: Train — first run pre-encodes all images (~15 min), then ~30s/epoch
python train_cifar_latent.py --img_size 256 --batch_size 128 --epochs 500

# Step 2: Generate
python inference_cifar_latent.py --cfg_scale 7.0

# With CFG ablation comparison
python inference_cifar_latent.py --cfg_scale 7.0 --compare
```

Outputs: `outputs_cifar_latent/cifar10_latent_cfg7.0_ddim50.png`

### Option C — BDD100K (requires manual data download)

Download BDD100K from Kaggle: https://www.kaggle.com/datasets/marquis03/bdd100k

```bash
# Pixel-space (baseline)
python train.py --dataset bdd100k --data_root data/bdd100k

# Generate
python inference.py --checkpoint checkpoints/ddpm_best.pt
```

---

## Key files explained

### `dit.py` — Paper-exact DiT

The main architecture file. Key components:

- `get_2d_sincos_pos_embed()` — fixed 2D sinusoidal positional embeddings as in the paper. **Not learnable** — registered as a buffer.
- `AdaLNZero` — Adaptive Layer Norm with zero initialization. The final projection is initialized to zeros so each DiT block acts as identity at the start of training.
- `DiT` — Full model. Supports unconditional (`num_classes=0`) and class-conditional (`num_classes=10`).
- `DiT_S`, `DiT_B`, `DiT_L`, `DiT_XL` — preset configurations matching the paper.

```python
# Unconditional (BDD100K style)
model = DiT_S(img_size=8, patch_size=1, in_channels=4)

# Class-conditional (CIFAR-10 style, paper-exact)
model = DiT_S(img_size=32, patch_size=2, in_channels=4, num_classes=10)
```

### `dit_conditional.py` — MNIST DiT

Separate conditional DiT for MNIST. Almost identical to `dit.py` but includes:
- `LabelEmbedding` — maps class index to embedding, with 10% null class dropout for CFG training
- `DiT_MNIST()` — preset for 28×28, patch=2, hidden=384, depth=8

### `vae_utils.py` — VAE helpers

```python
vae = load_vae(device)           # downloads stabilityai/sd-vae-ft-mse
latents = encode(vae, images)    # (B,3,H,W) → (B,4,H/8,W/8), scaled by 0.18215
images  = decode(vae, latents)   # (B,4,H/8,W/8) → (B,3,H,W)
```

The VAE is always frozen — no gradient updates. Scale factor 0.18215 matches the original LDM paper.

### `train_cifar_latent.py` — Main training script

Important features:
- **Latent caching** — pre-encodes all 60K images once, stores in `data/cifar10_latents/`. Subsequent runs load from cache instantly.
- **Safety guard** — refuses to start fresh if a checkpoint exists, preventing accidental overwrites.
- **EMA** — maintains exponential moving average of weights (decay=0.9999). Always use EMA weights for inference.
- **float16 + GradScaler** — stable on laptop GPU.

### `inference_cifar_latent.py` — Generation script

Key features:
- `generate()` — DDIM + CFG sampling in latent space
- `save_class_grid()` — generates grid with real reference row on top
- `save_denoising_progression()` — shows noise → image at key timesteps
- `save_cfg_comparison()` — side-by-side CFG=1 vs 3 vs 5

---

## Understanding the results

### What CFG does

Classifier-Free Guidance (Ho & Salimans, 2022) runs the model twice per step:

```
ε_guided = ε_uncond + scale × (ε_cond - ε_uncond)
```

- `scale=1.0` — no guidance, samples are diverse but class-ambiguous
- `scale=3.0` — moderate guidance, good balance of quality and diversity
- `scale=7.0` — strong guidance, most class-consistent but less diverse

The model is trained for this by randomly replacing 10% of class labels with a null token.

### Why CIFAR-10 results are blurry

At loss ~0.29, the model has learned class-conditional color and texture distributions but not object shapes. The DiT paper reaches FID 2.27 after 7M training steps (~14× more than our 500 epochs). Expected loss for recognizable object shapes: ~0.20, achievable with ~1000-1500 epochs total.

### Why the 4×4 tile artifact appears

With 32×32 latent and patch=2, each token covers a 16×16 pixel area in the output image. The model learns patch-level content but smooth cross-patch transitions require more training. This artifact decreases with longer training.

---

## Continuing the project

### To improve CIFAR-10 results

```bash
# Resume from best checkpoint and train to 1500 epochs
python train_cifar_latent.py --img_size 256 --batch_size 128 --epochs 1500

# Check samples every 10 epochs in samples_cifar_latent/
# Look for loss < 0.22 for recognizable shapes
```

### To add BDD100K class conditioning

BDD100K includes weather (clear/rainy/foggy), time-of-day (daytime/nighttime), and scene (highway/residential) labels. These can be loaded from the `bdd100k/labels/` JSON files and used as class conditioning signals, directly addressing the main reason BDD100K results are worse than CIFAR-10.

### To scale to DiT-B

Change one line in `train_cifar_latent.py`:
```python
# Replace DiT_S with DiT_B
from dit import DiT_B
model = DiT_B(img_size=latent_size, patch_size=2, in_channels=4, num_classes=10)
```

DiT-B has 130M params vs 67M for DiT-S — better generalization, roughly 2× slower per epoch.

### To run FID evaluation

```bash
pip install pytorch-fid
python evaluate.py --checkpoint checkpoints_cifar_latent/dit_cifar_latent_best.pt
```

---

## Checkpoints

Checkpoints are not included in this zip (too large). They can be downloaded from:
- **Google Drive:** `My Drive/dit_latent_checkpoints/` (BDD100K best, epoch 322)
- **Local:** Retrain from scratch using the scripts above

| Checkpoint | Epochs | Best loss | Notes |
|---|---|---|---|
| BDD100K pixel | 200 | FID 479 | U-Net baseline, noise output |
| BDD100K latent | 322 (best) | — | Night driving structure visible |
| MNIST | 310 | 0.1899 | All 10 digits clear |
| CIFAR-10 latent | 500 | 0.2932 | Correct colors, needs more training |

---

## Paper reference

```bibtex
@InProceedings{Peebles_2023_ICCV,
    author    = {Peebles, William and Xie, Saining},
    title     = {Scalable Diffusion Models with Transformers},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023},
    pages     = {4195-4205}
}
```

---

## Known issues

| Issue | Cause | Fix |
|---|---|---|
| `torch.compile` fails on Windows | Triton not available | Auto-detected and skipped |
| cuBLAS error with bfloat16 on RTX 5070 Ti laptop | Driver bug | Use float16 + GradScaler instead |
| OOM at batch=128 with img_size=256 | VRAM fragmentation | Restart Python, run again |
| `n_averaged` key error on EMA load | Prefix mismatch | strip() function handles this |
| 200s/epoch during training | num_workers > 0 on Windows | Set num_workers=0 automatically |
