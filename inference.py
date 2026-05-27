"""
inference.py
------------
Generate new road scenes and visualize the full denoising process.

This is your DEMO script — it produces:
    1. A grid of generated road scenes
    2. A denoising progression GIF (pure noise → road scene)
    3. A side-by-side comparison: real vs generated

Run:
    python inference.py --checkpoint checkpoints/ddpm_epoch_0100.pt \
                        --num_samples 8 \
                        --save_gif

"""

import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision.utils import make_grid

from noise_scheduler import DDPMScheduler
from unet import UNet
from dataset import denormalize, get_dataloader


# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="DDPM Inference — Generate Road Scenes")

    parser.add_argument("--checkpoint",  type=str, required=True,
                        help="Path to trained model checkpoint")
    parser.add_argument("--num_samples", type=int, default=8,
                        help="Number of images to generate")
    parser.add_argument("--image_size",  type=int, default=64)
    parser.add_argument("--save_gif",    action="store_true",
                        help="Save denoising progression as GIF")
    parser.add_argument("--gif_steps",   type=int, default=20,
                        help="Number of frames in the denoising GIF")
    parser.add_argument("--data_root",   type=str, default="data/kitti",
                        help="KITTI data path (for real vs generated comparison)")
    parser.add_argument("--output_dir",  type=str, default="outputs")

    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# 1. GENERATE A GRID OF ROAD SCENES
# ══════════════════════════════════════════════════════════════════════════════

def generate_samples(model, scheduler, num_samples, image_size, device):
    """
    Generate `num_samples` road scenes from pure Gaussian noise.

    Returns:
        images     : (N, C, H, W) generated images in [-1, 1]
        snapshots  : List of (timestep, image) for the first sample
    """
    print(f"\nGenerating {num_samples} road scenes...")

    shape = (num_samples, 3, image_size, image_size)
    images, snapshots = scheduler.sample(model, shape, save_every=50, device=device)

    print(f"Generation complete!")
    return images, snapshots


# ══════════════════════════════════════════════════════════════════════════════
# 2. VISUALIZE DENOISING PROGRESSION
#    Shows how pure noise transforms into a road scene step-by-step
# ══════════════════════════════════════════════════════════════════════════════

def plot_denoising_progression(snapshots, output_dir):
    """
    Create a side-by-side strip showing the denoising process.
    Snapshots: [(timestep, image_tensor), ...]
    """
    print("\nCreating denoising progression plot...")

    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(n * 3, 3))

    for i, (t_val, img) in enumerate(snapshots):
        # Take first image in batch, denormalize
        img_np = denormalize(img[0]).permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)

        axes[i].imshow(img_np)
        axes[i].set_title(f"t={t_val}", fontsize=9)
        axes[i].axis("off")

    plt.suptitle("Denoising Progression: Noise → Road Scene", fontsize=13, y=1.02)
    plt.tight_layout()

    path = output_dir / "denoising_progression.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. REAL vs GENERATED COMPARISON GRID
# ══════════════════════════════════════════════════════════════════════════════

def plot_real_vs_generated(real_images, generated_images, output_dir):
    """
    Create a comparison grid: top row = real KITTI, bottom row = generated.
    """
    print("\nCreating real vs generated comparison...")

    n = min(len(real_images), len(generated_images), 8)

    fig, axes = plt.subplots(2, n, figsize=(n * 2.5, 5))

    for i in range(n):
        # Real
        real_np = denormalize(real_images[i]).permute(1, 2, 0).numpy()
        axes[0, i].imshow(np.clip(real_np, 0, 1))
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Real", fontsize=11, fontweight="bold", color="green")

        # Generated
        gen_np = denormalize(generated_images[i]).permute(1, 2, 0).numpy()
        axes[1, i].imshow(np.clip(gen_np, 0, 1))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Generated", fontsize=11, fontweight="bold", color="blue")

    plt.suptitle("KITTI Road Scenes: Real vs DDPM Generated", fontsize=13)
    plt.tight_layout()

    path = output_dir / "real_vs_generated.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. DENOISING GIF  (optional, requires imageio)
# ══════════════════════════════════════════════════════════════════════════════

def save_denoising_gif(snapshots, output_dir, fps=8):
    """
    Save the denoising process as an animated GIF.
    This is your presentation demo video!
    """
    try:
        import imageio
    except ImportError:
        print("imageio not found — skipping GIF. Install with: pip install imageio")
        return

    print("\nCreating denoising GIF...")
    frames = []

    for t_val, img in snapshots:
        img_np = denormalize(img[0]).permute(1, 2, 0).numpy()
        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)

        # Add timestep label
        fig, ax = plt.subplots(1, 1, figsize=(3, 3))
        ax.imshow(img_np)
        ax.set_title(f"t = {t_val}", fontsize=12)
        ax.axis("off")
        fig.tight_layout()

        # Convert matplotlib figure to numpy array (Windows-compatible)
        fig.canvas.draw()
        try:
            frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        except AttributeError:
            # Windows TkAgg backend fallback
            buf = fig.canvas.tostring_argb()
            frame = np.frombuffer(buf, dtype=np.uint8)
            frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            frame = frame[:, :, 1:]  # ARGB → RGB (drop alpha channel)
        frames.append(frame)
        plt.close(fig)

    gif_path = output_dir / "denoising.gif"
    imageio.mimsave(str(gif_path), frames, fps=fps, loop=0)
    print(f"Saved GIF: {gif_path}")
    print("  → Use this GIF in your presentation slides!")


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE GRID OF GENERATED IMAGES
# ══════════════════════════════════════════════════════════════════════════════

def save_generated_grid(generated_images, output_dir):
    """Save a clean grid of generated road scenes."""
    imgs = denormalize(generated_images)
    grid = make_grid(imgs, nrow=4, padding=2, normalize=False)
    grid_np = grid.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(np.clip(grid_np, 0, 1))
    ax.axis("off")
    ax.set_title("DDPM Generated Road Scenes — KITTI Distribution", fontsize=13)
    plt.tight_layout()

    path = output_dir / "generated_grid.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on: {device}")

    # ── Load checkpoint ────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {})

    # ── Rebuild model + scheduler from checkpoint config ──────────────────
    scheduler = DDPMScheduler(
        num_timesteps = ckpt_args.get("num_timesteps", 1000),
        beta_start    = ckpt_args.get("beta_start", 1e-4),
        beta_end      = ckpt_args.get("beta_end", 0.02),
        schedule      = ckpt_args.get("schedule", "linear"),
        device        = str(device),
    )

    # Auto-detect model type from checkpoint — works for DiT and UNet
    model_type = ckpt_args.get("model", "UNet")
    patch_size  = ckpt_args.get("patch_size", None)  # read from checkpoint
    print(f"Detected model type  : {model_type}")

    if model_type == "DiT-S":
        from dit import DiT_S
        kwargs = {"patch_size": patch_size} if patch_size else {}
        model = DiT_S(img_size=args.image_size, **kwargs).to(device)
    elif model_type == "DiT-B":
        from dit import DiT_B
        kwargs = {"patch_size": patch_size} if patch_size else {}
        model = DiT_B(img_size=args.image_size, **kwargs).to(device)
    elif model_type == "DiT-L":
        from dit import DiT_L
        kwargs = {"patch_size": patch_size} if patch_size else {}
        model = DiT_L(img_size=args.image_size, **kwargs).to(device)
    else:  # UNet
        model = UNet(
            in_channels   = 3,
            base_channels = ckpt_args.get("base_channels", 64),
            time_emb_dim  = ckpt_args.get("time_emb_dim", 256),
        ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Model loaded! (trained for {ckpt['epoch']+1} epochs)")

    # ── Generate samples ───────────────────────────────────────────────────
    generated, snapshots = generate_samples(
        model, scheduler, args.num_samples, args.image_size, device
    )

    # ── Visualizations ─────────────────────────────────────────────────────
    save_generated_grid(generated.cpu(), output_dir)
    plot_denoising_progression(snapshots, output_dir)

    # Real vs generated comparison
    try:
        loader = get_dataloader(
            root        = args.data_root,
            image_size  = args.image_size,
            batch_size  = args.num_samples,
            num_workers = 0,
        )
        real_batch = next(iter(loader))
        plot_real_vs_generated(real_batch, generated.cpu(), output_dir)
    except Exception as e:
        print(f"Skipping real vs generated comparison: {e}")

    # GIF
    if args.save_gif:
        save_denoising_gif(snapshots, output_dir)

    print(f"\n✅ All outputs saved to: {output_dir}/")
    print("   generated_grid.png       — Grid of new road scenes")
    print("   denoising_progression.png — Noise → road scene strip")
    print("   real_vs_generated.png     — Side-by-side comparison")
    if args.save_gif:
        print("   denoising.gif             — Animated GIF for your presentation!")


if __name__ == "__main__":
    main()