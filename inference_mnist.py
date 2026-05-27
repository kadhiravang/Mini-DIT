"""
inference_mnist.py
------------------
Generate clean MNIST digits using:
  1. Classifier-Free Guidance (CFG)  — sharpens digit edges
  2. DDIM sampling                   — 50 steps instead of 1000, faster + cleaner

Run:
    python inference_mnist.py
    python inference_mnist.py --cfg_scale 5.0 --ddim_steps 100
    python inference_mnist.py --cfg_scale 1.0   # no guidance (baseline comparison)

Outputs saved to: outputs_mnist/
"""

import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image

from noise_scheduler import DDPMScheduler
from dit_conditional import DiT_MNIST


# ── Args ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  type=str,   default="checkpoints_mnist/dit_mnist_best.pt")
    p.add_argument("--output_dir",  type=str,   default="outputs_mnist")
    p.add_argument("--cfg_scale",   type=float, default=3.0,
                   help="CFG guidance strength. 1.0=none, 3.0=recommended, 5.0=strong")
    p.add_argument("--ddim_steps",  type=int,   default=50,
                   help="DDIM steps. 50 is fast+clean. 200 for max quality.")
    p.add_argument("--n_per_class", type=int,   default=5,
                   help="Samples per digit class (0-9)")
    p.add_argument("--compare",     action="store_true",
                   help="Also generate no-CFG baseline for comparison")
    return p.parse_args()


# ── Load model ────────────────────────────────────────────────────────────────
def load_model(ckpt_path, device):
    def strip(sd):
        return {k.replace("_orig_mod.", "").replace("module.", ""): v
                for k, v in sd.items()
                if not k.startswith("n_averaged")}

    print(f"Loading: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DiT_MNIST().to(device)

    if "ema_model" in ckpt:
        model.load_state_dict(strip(ckpt["ema_model"]), strict=False)
        print(f"  EMA weights loaded")
    else:
        model.load_state_dict(strip(ckpt["model"]), strict=False)
        print(f"  Raw weights loaded")

    model.eval()
    epoch     = ckpt.get("epoch", 0) + 1
    best_loss = ckpt.get("best_loss", 0)
    print(f"  Epoch {epoch} | Best loss: {best_loss:.4f}\n")
    return model


# ── DDIM + CFG sampling ───────────────────────────────────────────────────────
@torch.no_grad()
def generate(model, scheduler, labels, device,
             ddim_steps=50, cfg_scale=3.0):
    """
    DDIM sampling with Classifier-Free Guidance.

    CFG formula: pred = pred_uncond + scale * (pred_cond - pred_uncond)
    - scale=1.0  →  no guidance (same as standard sampling)
    - scale=3.0  →  recommended for MNIST (sharp, diverse)
    - scale=5.0  →  very sharp but less diverse
    - scale=7.0+ →  oversaturated, avoid

    DDIM: deterministic sampling in ~50 steps instead of 1000 stochastic steps.
    Usually produces cleaner results than full DDPM at fewer steps.
    """
    total       = len(labels)
    null_labels = torch.full_like(labels, model.num_classes)  # null class

    # Evenly spaced DDIM timesteps
    step_size = scheduler.T // ddim_steps
    timesteps = list(reversed(range(0, scheduler.T, step_size)))

    x = torch.randn(total, 1, model.img_size, model.img_size, device=device)

    for i, t_val in enumerate(timesteps):
        t = torch.full((total,), t_val, device=device, dtype=torch.long)

        # Run model twice: once conditioned, once unconditioned
        pred_cond   = model(x, t, labels,      training=False)
        pred_uncond = model(x, t, null_labels, training=False)

        # CFG: push output toward the conditioned direction
        pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

        # DDIM update step
        alpha_t = scheduler.alpha_cumprod[t_val]
        if i + 1 < len(timesteps):
            alpha_t1 = scheduler.alpha_cumprod[timesteps[i + 1]]
        else:
            alpha_t1 = torch.tensor(1.0, device=device)

        # Predict clean image from noisy image + predicted noise
        x0_pred = (x - (1 - alpha_t).sqrt() * pred) / alpha_t.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)  # clip for stability

        # DDIM next step
        x = alpha_t1.sqrt() * x0_pred + (1 - alpha_t1).sqrt() * pred

    # Denormalize [-1, 1] → [0, 1]
    return ((x * 0.5 + 0.5).clamp(0, 1)).cpu()


# ── Save digit grid ───────────────────────────────────────────────────────────
def save_digit_grid(images, n_per_class, output_dir, filename, title):
    """Save a clean grid: columns = digit classes, rows = samples."""
    n_classes = 10
    grid = make_grid(images, nrow=n_classes, padding=3, normalize=False)
    grid_np = grid.permute(1, 2, 0).numpy()  # (C, H, W) → (H, W, C)
    if grid_np.shape[2] == 1:
        grid_np = grid_np[:, :, 0]  # truly grayscale → (H, W)

    fig, ax = plt.subplots(figsize=(14, 1.8 * n_per_class))
    ax.imshow(grid_np, vmin=0, vmax=1)
    ax.axis("off")

    # Column labels
    img_w = grid_np.shape[1]
    col_w = img_w / n_classes
    digit_labels = [str(d) for d in range(n_classes)]
    for i, label in enumerate(digit_labels):
        ax.text((i + 0.5) * col_w, -8, f"Digit {label}",
                ha="center", va="bottom", fontsize=10, color="#333")

    ax.set_title(title, fontsize=13, pad=20)
    plt.tight_layout()
    path = Path(output_dir) / filename
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")
    return path


# ── Denoising progression ─────────────────────────────────────────────────────
@torch.no_grad()
def save_progression(model, scheduler, device, digit,
                     cfg_scale, ddim_steps, output_dir):
    """Show noise → digit denoising at key timesteps."""
    null_label = torch.tensor([model.num_classes], device=device)
    label      = torch.tensor([digit], device=device)

    step_size = scheduler.T // ddim_steps
    timesteps = list(reversed(range(0, scheduler.T, step_size)))

    # Capture snapshots at these timestep indices
    snap_indices = [0, len(timesteps)//6, len(timesteps)//3,
                    len(timesteps)//2, 2*len(timesteps)//3,
                    5*len(timesteps)//6, len(timesteps)-1]

    x         = torch.randn(1, 1, model.img_size, model.img_size, device=device)
    snapshots  = []

    for i, t_val in enumerate(timesteps):
        t = torch.full((1,), t_val, device=device, dtype=torch.long)
        pred_cond   = model(x, t, label,      training=False)
        pred_uncond = model(x, t, null_label, training=False)
        pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

        alpha_t  = scheduler.alpha_cumprod[t_val]
        alpha_t1 = (scheduler.alpha_cumprod[timesteps[i+1]]
                    if i+1 < len(timesteps) else torch.tensor(1.0, device=device))
        x0 = ((x - (1 - alpha_t).sqrt() * pred) / alpha_t.sqrt()).clamp(-1, 1)
        x  = alpha_t1.sqrt() * x0 + (1 - alpha_t1).sqrt() * pred

        if i in snap_indices:
            snapshots.append((t_val, x.clone().cpu()))

    n   = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.5, 3))
    for i, (t_val, img) in enumerate(snapshots):
        img_np = ((img[0, 0] * 0.5 + 0.5).clamp(0, 1)).numpy()
        axes[i].imshow(img_np, cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"t={t_val}", fontsize=9)
        axes[i].axis("off")

    plt.suptitle(
        f"Denoising progression — digit '{digit}' "
        f"(CFG={cfg_scale}, DDIM {ddim_steps} steps)",
        fontsize=12, y=1.03)
    plt.tight_layout()
    path = Path(output_dir) / f"progression_digit_{digit}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")


# ── Comparison: with vs without CFG ──────────────────────────────────────────
def save_cfg_comparison(model, scheduler, device,
                         ddim_steps, output_dir):
    """Side-by-side: no CFG vs CFG=3.0 vs CFG=5.0"""
    print("\nGenerating CFG comparison (3 runs)...")
    n_per_class = 3
    labels = torch.arange(10).repeat_interleave(n_per_class).to(device)

    results = {}
    for scale in [1.0, 3.0, 5.0]:
        print(f"  CFG scale = {scale}...")
        imgs = generate(model, scheduler, labels, device,
                        ddim_steps=ddim_steps, cfg_scale=scale)
        results[scale] = imgs

    fig, axes = plt.subplots(3, 1, figsize=(16, 3 * n_per_class))
    labels_str = ["No guidance (CFG=1.0)",
                  "CFG = 3.0 (recommended)",
                  "CFG = 5.0 (strong)"]

    for row, (scale, label_str) in enumerate(zip([1.0, 3.0, 5.0], labels_str)):
        grid    = make_grid(results[scale], nrow=10, padding=3, normalize=False)
        grid_np = grid.permute(1, 2, 0).numpy()
        axes[row].imshow(grid_np, vmin=0, vmax=1)
        axes[row].set_title(label_str, fontsize=11, loc="left", pad=6)
        axes[row].axis("off")

    plt.suptitle("Effect of Classifier-Free Guidance on digit quality",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = Path(output_dir) / "cfg_comparison.png"
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out  = Path(args.output_dir)
    out.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"CFG    : {args.cfg_scale}")
    print(f"DDIM   : {args.ddim_steps} steps\n")

    model     = load_model(args.checkpoint, device)
    scheduler = DDPMScheduler(num_timesteps=1000, schedule="cosine", device=str(device))

    # ── Main digit grid ───────────────────────────────────────────────────
    n  = args.n_per_class
    labels = torch.arange(10).repeat_interleave(n).to(device)

    print(f"Generating {n * 10} digits with CFG={args.cfg_scale}, "
          f"DDIM={args.ddim_steps} steps...")
    images = generate(model, scheduler, labels, device,
                      ddim_steps=args.ddim_steps, cfg_scale=args.cfg_scale)

    save_digit_grid(
        images, n, out,
        f"digits_cfg{args.cfg_scale}_ddim{args.ddim_steps}.png",
        f"Class-conditional DiT — MNIST  |  CFG={args.cfg_scale}  |  "
        f"DDIM {args.ddim_steps} steps"
    )

    # ── Denoising progressions ────────────────────────────────────────────
    print("\nGenerating denoising progressions...")
    for digit in [3, 7, 0, 8]:
        save_progression(model, scheduler, device, digit,
                         args.cfg_scale, args.ddim_steps, out)

    # ── CFG comparison (if requested) ─────────────────────────────────────
    if args.compare:
        save_cfg_comparison(model, scheduler, device, args.ddim_steps, out)

    print(f"\nAll outputs saved to: {out}/")
    print(f"  digits_cfg{args.cfg_scale}_ddim{args.ddim_steps}.png  — main figure")
    print(f"  progression_digit_*.png                                — denoising")
    if args.compare:
        print(f"  cfg_comparison.png                                     — CFG ablation")


if __name__ == "__main__":
    main()
