"""
evaluate.py
-----------
Compute evaluation metrics for generated road scenes:

    1. FID Score  (Fréchet Inception Distance)   — lower is better
       Measures how similar the distribution of generated images is
       to the distribution of real KITTI road images.

    2. Inception Score (IS)                       — higher is better
       Measures quality + diversity of generated images.

    3. SSIM (Structural Similarity Index)         — higher is better
       Structural similarity between pairs of real and generated.

Prerequisites:
    pip install pytorch-fid
    pip install scikit-image

Run:
    python evaluate.py --checkpoint checkpoints/ddpm_epoch_0100.pt \
                       --data_root data/kitti \
                       --num_samples 200
"""

import argparse
import os
from pathlib import Path

import torch
import numpy as np
from torchvision.utils import save_image

from noise_scheduler import DDPMScheduler
from unet import UNet
from dataset import get_dataloader, denormalize


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DDPM on KITTI")
    parser.add_argument("--checkpoint",  type=str, required=True)
    parser.add_argument("--data_root",   type=str, default="data/kitti")
    parser.add_argument("--image_size",  type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of images to generate for FID evaluation")
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--output_dir",  type=str, default="eval_outputs")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# GENERATE IMAGES FOR EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_for_eval(model, scheduler, num_samples, image_size, batch_size, device, save_dir):
    """
    Generate `num_samples` images and save them to disk.
    FID computation requires images saved as files.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    while generated < num_samples:
        n = min(batch_size, num_samples - generated)
        shape = (n, 3, image_size, image_size)

        print(f"Generating batch {generated // batch_size + 1} "
              f"({generated + n}/{num_samples})...")

        with torch.no_grad():
            images, _ = scheduler.sample(model, shape, save_every=999, device=device)

        images = denormalize(images.cpu())  # → [0, 1]

        for i, img in enumerate(images):
            path = save_dir / f"gen_{generated + i:05d}.png"
            save_image(img, path)

        generated += n

    print(f"Saved {generated} generated images to: {save_dir}")


def save_real_images(data_root, image_size, num_samples, batch_size, save_dir):
    """
    Save real KITTI images for FID comparison.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    loader = get_dataloader(
        root        = data_root,
        image_size  = image_size,
        batch_size  = batch_size,
        num_workers = 2,
    )

    saved = 0
    for batch in loader:
        imgs = denormalize(batch)  # → [0, 1]
        for img in imgs:
            if saved >= num_samples:
                break
            path = save_dir / f"real_{saved:05d}.png"
            save_image(img, path)
            saved += 1
        if saved >= num_samples:
            break

    print(f"Saved {saved} real images to: {save_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# FID SCORE  (uses pytorch-fid library)
# ══════════════════════════════════════════════════════════════════════════════

def compute_fid(real_dir, gen_dir):
    """
    Compute FID between real and generated image directories.
    Requires: pip install pytorch-fid

    FID Score Guide:
        < 10   : Excellent — images nearly indistinguishable from real
        10-50  : Good — visually plausible but some differences
        50-100 : Moderate — clear differences visible
        > 100  : Poor
    """
    try:
        from pytorch_fid import fid_score
        fid = fid_score.calculate_fid_given_paths(
            [str(real_dir), str(gen_dir)],
            batch_size=50,
            device="cuda" if torch.cuda.is_available() else "cpu",
            dims=2048,
        )
        return fid
    except ImportError:
        print("pytorch-fid not installed. Run: pip install pytorch-fid")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SSIM  (per-image structural similarity)
# ══════════════════════════════════════════════════════════════════════════════

def compute_ssim(real_images, gen_images):
    """
    Compute average SSIM between corresponding real and generated images.
    Requires: pip install scikit-image
    """
    try:
        from skimage.metrics import structural_similarity as ssim
        import torchvision.transforms.functional as TF

        scores = []
        n = min(len(real_images), len(gen_images))

        for i in range(n):
            real_np = real_images[i].permute(1, 2, 0).numpy()
            gen_np  = gen_images[i].permute(1, 2, 0).numpy()
            score   = ssim(real_np, gen_np, channel_axis=2, data_range=1.0)
            scores.append(score)

        return np.mean(scores)
    except ImportError:
        print("scikit-image not installed. Run: pip install scikit-image")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}\n")

    # ── Load model ────────────────────────────────────────────────────────
    ckpt      = torch.load(args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {})

    scheduler = DDPMScheduler(
        num_timesteps = ckpt_args.get("num_timesteps", 1000),
        beta_start    = ckpt_args.get("beta_start", 1e-4),
        beta_end      = ckpt_args.get("beta_end", 0.02),
        device        = str(device),
    )

    # Auto-detect model type from checkpoint
    model_type = ckpt_args.get("model", "UNet")
    print(f"Detected model type: {model_type}")

    if model_type == "DiT-S":
        from dit import DiT_S
        model = DiT_S(img_size=args.image_size).to(device)
    elif model_type == "DiT-B":
        from dit import DiT_B
        model = DiT_B(img_size=args.image_size).to(device)
    elif model_type == "DiT-L":
        from dit import DiT_L
        model = DiT_L(img_size=args.image_size).to(device)
    else:
        model = UNet(
            in_channels   = 3,
            base_channels = ckpt_args.get("base_channels", 64),
            time_emb_dim  = ckpt_args.get("time_emb_dim", 256),
        ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt['epoch']+1})\n")

    # ── Generate images ───────────────────────────────────────────────────
    gen_dir  = output_dir / "generated"
    real_dir = output_dir / "real"

    generate_for_eval(model, scheduler, args.num_samples,
                      args.image_size, args.batch_size, device, gen_dir)
    save_real_images(args.data_root, args.image_size,
                     args.num_samples, args.batch_size, real_dir)

    # ── Compute metrics ───────────────────────────────────────────────────
    print("\n" + "="*50)
    print("  EVALUATION RESULTS")
    print("="*50)

    # FID
    fid = compute_fid(real_dir, gen_dir)
    if fid is not None:
        print(f"  FID Score  : {fid:.2f}  (lower is better, <50 is good for 64px)")

    # SSIM — load a small batch for quick comparison
    try:
        loader   = get_dataloader(args.data_root, args.image_size, args.batch_size, 0)
        real_bat = denormalize(next(iter(loader)))
        gen_bat  = denormalize(
            scheduler.sample(model, (args.batch_size, 3, args.image_size, args.image_size),
                             save_every=999, device=device)[0].cpu()
        )
        ssim_score = compute_ssim(real_bat, gen_bat)
        if ssim_score is not None:
            print(f"  SSIM Score : {ssim_score:.4f}  (higher is better, 1.0 = identical)")
    except Exception as e:
        print(f"  SSIM: skipped ({e})")

    print("="*50)

    # ── Save results to text file ──────────────────────────────────────────
    results_path = output_dir / "results.txt"
    with open(results_path, "w") as f:
        f.write(f"DDPM Evaluation Results\n")
        f.write(f"Checkpoint : {args.checkpoint}\n")
        f.write(f"Num Samples: {args.num_samples}\n")
        f.write(f"Image Size : {args.image_size}x{args.image_size}\n\n")
        if fid is not None:
            f.write(f"FID Score  : {fid:.2f}\n")
        if ssim_score is not None:
            f.write(f"SSIM Score : {ssim_score:.4f}\n")

    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()