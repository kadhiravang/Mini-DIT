# DiT — Diffusion Transformers

> PyTorch implementation of **Scalable Diffusion Models with Transformers** (Peebles & Xie, ICCV 2023) — built from scratch, validated on MNIST, applied to BDD100K and CIFAR-10.

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![IIT](https://img.shields.io/badge/IIT-CS584%20S26-red)](https://iit.edu)

**Authors:** Kadhiravan Gopal · Nithiyashree Gnanavelu  
**Course:** CS584 Machine Learning · Illinois Institute of Technology · Spring 2026  
**Paper:** [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)

---

## What we built

We replace the U-Net in latent diffusion models with a Vision Transformer (DiT) and validate it through five progressive experiments. The architecture is proven working — all 10 MNIST digit classes generate clearly, and CIFAR-10 latent DiT produces correct class-conditional color distributions.

| Experiment | Dataset | Result |
|---|---|---|
| DDPM + U-Net baseline | BDD100K 64×64 | FID 479 — pixel space fails |
| Pixel-space DiT | BDD100K 64×64 | FID 479 — need VAE |
| Latent DiT | BDD100K 64×64 | Epoch 322 — night driving structure visible ✅ |
| **Class-conditional DiT** | **MNIST 28×28** | **All 10 digits clearly recognizable ✅** |
| Paper-exact Latent DiT | CIFAR-10 → 256×256 | Correct color distributions per class ✅ |

---

## Results

### MNIST — All 10 digit classes (CFG=3.0, DDIM 50 steps, Epoch 310)
> patch=2 · 196 tokens · hidden=384 · depth=8 · ~47M params

Each column is one digit class (0–9). All 10 classes are clearly recognizable, confirming AdaLN-Zero conditioning, CFG training, and DDIM inference are correctly implemented.

### BDD100K Latent DiT — Best at Epoch 322
> DiT-S · 8×8×4 latent · 64 tokens · 564 epochs on A100

Generated samples show night driving color distribution, traffic light patterns, and rough road structure. Model overfits after epoch 322 due to 18× dataset size gap vs the paper (70K vs 1.28M images).

### CIFAR-10 Paper-exact — CFG ablation (500 epochs)
> DiT-S/2 · 32×32×4 latent · 256 tokens · fixed sinusoidal pos embed

CFG=1.0 → all classes look similar. CFG=3.0 → color separation emerges. CFG=7.0 → strongest class-specific colors (airplane=sky blue, frog=green, ship=blue water).

---

## Project structure

```
├── dit.py                     ← Paper-exact DiT — fixed 2D sinusoidal pos embed
├── dit_conditional.py         ← Class-conditional DiT for MNIST
├── noise_scheduler.py         ← DDPM cosine schedule, forward/reverse process
├── unet.py                    ← U-Net baseline (Phase 1)
├── vae_utils.py               ← SD VAE encode/decode, scale=0.18215
├── dataset.py                 ← BDD100K + KITTI dataloaders
│
├── train.py                   ← BDD100K pixel-space training
├── train_mnist.py             ← MNIST class-conditional DiT ← PROVEN WORKING
├── train_cifar.py             ← CIFAR-10 pixel-space DiT
├── train_cifar_latent.py      ← Paper-exact latent DiT on CIFAR-10 ← MAIN
│
├── inference.py               ← BDD100K generation
├── inference_mnist.py         ← MNIST — CFG + DDIM generation
├── inference_cifar.py         ← CIFAR-10 pixel-space generation
├── inference_cifar_latent.py  ← CIFAR-10 latent — CFG + DDIM + real reference
├── inference_compare.py       ← MNIST vs BDD100K side-by-side figure
│
└── evaluate.py                ← FID + SSIM metrics
```

---

## Installation

```bash
# Python 3.10+ required
# Install PyTorch first — match your CUDA version

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.8 (RTX 5070 Ti / Blackwell — needs nightly)
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# Then install remaining dependencies
pip install diffusers transformers accelerate
pip install matplotlib scikit-image pytorch-fid imageio
```

**Verify GPU:**
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> **Windows note:** `torch.compile` requires Triton which is unavailable on Windows. All training scripts auto-detect the platform and skip compilation — no code changes needed.

---

## Quickstart

### Option A — MNIST (fastest · proves architecture · ~2 hours)

The cleanest demonstration of the architecture. Downloads automatically, no manual data needed.

```bash
# Train
python train_mnist.py --epochs 300

# Resume if interrupted
python train_mnist.py --epochs 500

# Generate all 10 digit classes with CFG + DDIM
python inference_mnist.py --cfg_scale 3.0

# Generate with CFG ablation comparison (1.0 vs 3.0 vs 5.0)
python inference_mnist.py --compare

# Denoising progressions for specific digits
python inference_mnist.py --cfg_scale 3.0 --ddim_steps 50
```

**Outputs:** `outputs_mnist/`
- `digits_cfg3.0_ddim50.png` — main digit grid
- `progression_digit_3.png` — noise → 3 denoising strip
- `progression_digit_7.png` — noise → 7 denoising strip
- `cfg_comparison.png` — CFG ablation figure

**Expected results by epoch:**

| Epoch | Loss | What you see |
|---|---|---|
| 10 | ~0.25 | Faint digit shapes |
| 50 | ~0.21 | Recognizable digits |
| 150 | ~0.20 | Clean sharp digits |
| 310 | 0.1899 | All 10 classes clear ✅ |

---

### Option B — Paper-exact CIFAR-10 Latent DiT (~5 hours)

Full paper-exact pipeline: VAE latent space, fixed sinusoidal positional embeddings, DiT-S/2, CFG.

```bash
# Step 1: Train
# First run pre-encodes 50K images to latents (~15 min, one time only)
# Subsequent runs load from cache — ~30s/epoch
python train_cifar_latent.py --img_size 256 --batch_size 128 --epochs 500

# Resume from best checkpoint
python train_cifar_latent.py --img_size 256 --batch_size 128 --epochs 1500 \
  --resume checkpoints_cifar_latent/dit_cifar_latent_best.pt

# Step 2: Generate
python inference_cifar_latent.py --cfg_scale 7.0

# With real reference row + CFG comparison
python inference_cifar_latent.py --cfg_scale 7.0 --compare
```

**Pipeline:**
```
CIFAR 32×32 → resize 256×256 → VAE → 32×32×4 latent → patch=2
→ 256 tokens → DiT-S/2 (depth=12, hidden=384) → MSE loss
→ DDIM + CFG → VAE decode → 256×256 output
```

**Outputs:** `outputs_cifar_latent/`
- `cifar10_latent_cfg7.0_ddim50.png` — class grid with real reference row
- `cfg_comparison.png` — CFG=1 vs 3 vs 5 ablation
- `progression_airplane.png` — latent denoising for airplane class

---

### Option C — BDD100K Latent DiT (requires Kaggle download)

```bash
# Download BDD100K
pip install kaggle
kaggle datasets download -d marquis03/bdd100k -p data/bdd100k --unzip

# Train
python train.py --dataset bdd100k --data_root data/bdd100k

# Generate
python inference.py --checkpoint checkpoints/ddpm_best.pt
```

---

## Architecture

### Core: DiT Block

```
Input x  (B, N, D)
     │
     ▼
 AdaLN-Zero  ← cond = t_emb + label_emb
     │         scale, shift, gate × 6
     ▼
 LayerNorm → Multi-Head Self-Attention → gated residual add
     │
     ▼
 LayerNorm → FFN (GELU, 4× expansion) → gated residual add
     │
     ▼
Output x  (B, N, D)
```

**Key design choices:**
- **AdaLN-Zero** — final projection zero-initialized → each block starts as identity function → stable early training
- **Fixed 2D sinusoidal pos embed** — pre-computed, registered as non-trainable buffer, matches paper exactly
- **CFG training** — 10% of labels replaced with null token → model learns conditioned + unconditioned generation simultaneously

### Model configurations

| Config | Depth | Hidden | Heads | Params | Used for |
|---|---|---|---|---|---|
| DiT-S | 12 | 384 | 6 | 33M | All experiments |
| DiT-B | 12 | 768 | 12 | 130M | Future work |
| DiT-L | 24 | 1024 | 16 | 458M | Not used |
| DiT-XL | 28 | 1152 | 16 | 675M | Paper SOTA |

### MNIST-specific: ConditionalDiT

```python
# Label conditioning — key addition vs unconditional DiT
self.label_embedder = LabelEmbedding(num_classes=10, hidden_size=384,
                                      dropout_prob=0.1)  # 10% null for CFG

# Conditioning = timestep + label
cond = self.t_embedder(t) + self.label_embedder(labels, training)
```

---

## Training details

| Parameter | Value |
|---|---|
| Optimizer | AdamW, lr=1e-4, weight_decay=0 |
| LR schedule | Cosine annealing |
| EMA decay | 0.9999 (always use EMA for inference) |
| Noise schedule | Cosine (Nichol & Dhariwal, 2021) |
| Timesteps | T=1000 |
| CFG null dropout | 10% |
| Precision | float16 + GradScaler |
| VAE scale | 0.18215 |
| DDIM steps | 50 (inference) |

### Latent pre-caching (key optimization)

Instead of running the VAE on every training batch:

```
Without caching: ~215 seconds/epoch (VAE encode on every batch)
With caching:    ~30 seconds/epoch  (load pre-computed latents)
Speedup:         7×
```

All 50K CIFAR images are encoded once (~15 min) and cached to `data/cifar10_latents/`. Every subsequent run loads from cache instantly.

---

## Inference

### CFG + DDIM

```python
# Run model twice per step — conditioned and unconditioned
pred_cond   = model(x, t, labels,      training=False)
pred_uncond = model(x, t, null_labels, training=False)

# Push output toward class-specific direction
pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

# DDIM deterministic step (50 steps instead of 1000)
x0 = ((x - (1-alpha_t).sqrt() * pred) / alpha_t.sqrt()).clamp(-1, 1)
x  = alpha_t1.sqrt() * x0 + (1-alpha_t1).sqrt() * pred
```

**CFG scale guide:**

| Scale | Effect |
|---|---|
| 1.0 | No guidance — diverse but class-ambiguous |
| 3.0 | Balanced — recommended for MNIST |
| 5.0 | Strong — good for CIFAR-10 |
| 7.0 | Very strong — best class separation on CIFAR-10 |

---

## Checkpoints

Not included in the repository (too large). Download from Google Drive:

| Checkpoint | Epochs | Best loss | Notes |
|---|---|---|---|
| BDD100K latent | 322 (best) | — | Night driving structure visible |
| MNIST | 310 | 0.1899 | All 10 digits clear ✅ |
| CIFAR-10 latent | 500 | 0.2932 | Correct colors, needs more training |

---

## Gap vs paper

| Factor | Paper (DiT-XL/2) | Ours (DiT-S) |
|---|---|---|
| Dataset | ImageNet 1.28M | CIFAR-10 50K |
| Training steps | 7M | ~400K |
| Model size | 675M params | 33M params |
| Latent tokens | 256 (matched) | 256 ✅ |
| Pos embedding | Fixed sinusoidal (matched) | Fixed sinusoidal ✅ |
| VAE | sd-vae-ft-mse (matched) | sd-vae-ft-mse ✅ |
| FID | 2.27 | Not computed (MNIST/CIFAR-10) |

The architecture is correct — MNIST proves it. The quality gap is entirely explained by dataset scale (18×), training steps (17×), and model size (20×).

---

## Continuing this project

**To get recognizable CIFAR-10 objects:**
```bash
# Need ~1000-1500 epochs total, loss ~0.20
python train_cifar_latent.py --img_size 256 --batch_size 128 --epochs 1500 \
  --resume checkpoints_cifar_latent/dit_cifar_latent_best.pt
```

**To add BDD100K class conditioning:**
BDD100K includes weather (clear/rainy/foggy), time-of-day (daytime/nighttime), and scene labels in `bdd100k/labels/*.json`. Load these as class indices and pass to `DiT_S(..., num_classes=N)`.

**To scale to DiT-B:**
```python
# In train_cifar_latent.py, one line change:
from dit import DiT_B
model = DiT_B(img_size=latent_size, patch_size=2, in_channels=4, num_classes=10)
```

---

## Known issues

| Issue | Cause | Fix |
|---|---|---|
| `torch.compile` crashes on Windows | Triton unavailable | Auto-skipped on Windows |
| cuBLAS error with bfloat16 on RTX 5070 Ti | Blackwell driver bug | Use float16 + GradScaler |
| OOM at batch=128 | VRAM fragmentation | Restart Python, try again |
| EMA key prefix error on resume | `module.` / `_orig_mod.` prefix | `strip()` function in each script handles this |
| 200s/epoch on Windows | `num_workers > 0` | Auto-set to 0 on Windows |

---

## Citation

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

## References

- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022
- Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, NeurIPS Workshop 2021
- Nichol & Dhariwal, *Improved DDPMs*, ICML 2021
