"""
inference_cifar_latent.py
-------------------------
Generate CIFAR-10 images from the paper-exact latent DiT.

Uses DDIM + CFG for clean results.

Run:
    python inference_cifar_latent.py
    python inference_cifar_latent.py --cfg_scale 5.0 --ddim_steps 100
    python inference_cifar_latent.py --compare

Outputs saved to: outputs_cifar_latent/
"""

import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image

from noise_scheduler import DDPMScheduler
from dit import DiT_S
from vae_utils import load_vae, decode

CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  type=str,
                   default="checkpoints_cifar_latent/dit_cifar_latent_best.pt")
    p.add_argument("--output_dir",  type=str,   default="outputs_cifar_latent")
    p.add_argument("--cfg_scale",   type=float, default=4.0)
    p.add_argument("--ddim_steps",  type=int,   default=50)
    p.add_argument("--n_per_class", type=int,   default=5)
    p.add_argument("--compare",     action="store_true")
    return p.parse_args()


def strip(sd):
    return {k.replace("_orig_mod.", "").replace("module.", ""): v
            for k, v in sd.items() if not k.startswith("n_averaged")}


def load_model(ckpt_path, device):
    print(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    cfg         = ckpt.get("config", {})
    latent_size = cfg.get("latent_size", 16)
    num_classes = cfg.get("num_classes", 10)
    patch_size  = cfg.get("patch_size", 2)

    model = DiT_S(
        img_size    = latent_size,
        patch_size  = patch_size,
        in_channels = 4,
        num_classes = num_classes,
    ).to(device)

    if "ema_model" in ckpt:
        model.load_state_dict(strip(ckpt["ema_model"]), strict=False)
        print("  EMA weights loaded")
    else:
        model.load_state_dict(strip(ckpt["model"]), strict=False)
        print("  Raw weights loaded")

    model.eval()
    epoch     = ckpt.get("epoch", 0) + 1
    best_loss = ckpt.get("best_loss", 0)
    print(f"  Epoch {epoch} | Best loss: {best_loss:.4f}")
    print(f"  Latent size: {latent_size}×{latent_size} | "
          f"Tokens: {(latent_size//patch_size)**2} | "
          f"Pos embed: fixed sinusoidal\n")
    return model, latent_size


@torch.no_grad()
def generate(model, scheduler, vae, labels, device,
             latent_size, ddim_steps=50, cfg_scale=4.0):
    """DDIM + CFG generation in latent space → decode to images."""
    total       = len(labels)
    null_labels = torch.full_like(labels, model.num_classes)

    step_size = scheduler.T // ddim_steps
    timesteps = list(reversed(range(0, scheduler.T, step_size)))

    x = torch.randn(total, 4, latent_size, latent_size, device=device)

    for i, t_val in enumerate(timesteps):
        t = torch.full((total,), t_val, device=device, dtype=torch.long)

        pred_cond   = model(x, t, labels,      training=False)
        pred_uncond = model(x, t, null_labels, training=False)
        pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)

        alpha_t  = scheduler.alpha_cumprod[t_val]
        alpha_t1 = (scheduler.alpha_cumprod[timesteps[i+1]]
                    if i+1 < len(timesteps) else torch.tensor(1.0, device=device))
        x0 = ((x - (1 - alpha_t).sqrt() * pred) / alpha_t.sqrt()).clamp(-1, 1)
        x  = alpha_t1.sqrt() * x0 + (1 - alpha_t1).sqrt() * pred

    # Decode latents → pixels
    images = decode(vae, x)
    return ((images * 0.5 + 0.5).clamp(0, 1)).cpu()


def get_real_samples(n_per_class=5, img_size=64):
    """
    Load n_per_class real CIFAR-10 images per class for reference.
    Returns (50, 3, H, W) tensor in [0, 1], ordered by class.
    """
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    dataset = datasets.CIFAR10(root="data/cifar10", train=False,
                               download=True, transform=transform)

    # Collect n_per_class images per class in order
    class_imgs  = {i: [] for i in range(10)}
    for img, label in dataset:
        if len(class_imgs[label]) < n_per_class:
            class_imgs[label].append(img)
        if all(len(v) == n_per_class for v in class_imgs.values()):
            break

    # Stack in class order: [all class-0, all class-1, ...]
    ordered = []
    for c in range(10):
        ordered.extend(class_imgs[c])
    return torch.stack(ordered)  # (n_per_class*10, 3, H, W)


def save_class_grid(images, n_per_class, output_dir, filename, title,
                    real_images=None):
    """
    Save generated image grid. If real_images provided, shows
    a real reference row above the generated rows.
    """
    n_classes = 10

    if real_images is not None:
        # Show 1 real reference row on top, then generated rows below
        # Real: pick first sample per class → (10, 3, H, W)
        real_row = real_images[::n_per_class]  # one per class
        real_grid = make_grid(real_row, nrow=n_classes,
                              padding=3, normalize=False)
        gen_grid  = make_grid(images, nrow=n_classes,
                              padding=3, normalize=False)

        real_np = real_grid.permute(1, 2, 0).numpy()
        gen_np  = gen_grid.permute(1, 2, 0).numpy()

        # Stack with a separator line
        sep    = np.ones((6, real_np.shape[1], 3), dtype=np.float32) * 0.85
        combined = np.concatenate([real_np, sep, gen_np], axis=0)

        fig, ax = plt.subplots(figsize=(16, 2.2 * (n_per_class + 1.5)))
        ax.imshow(np.clip(combined, 0, 1))
        ax.axis("off")

        # Real label on left
        real_h = real_np.shape[0]
        ax.text(-8, real_h / 2, "Real", ha="right", va="center",
                fontsize=10, color="#555", rotation=90)
        ax.text(-8, real_h + 6 + gen_np.shape[0] / 2, "Generated",
                ha="right", va="center", fontsize=10, color="#333", rotation=90)

        # Class labels at bottom
        img_w = combined.shape[1]
        col_w = img_w / n_classes
        for i, name in enumerate(CIFAR_CLASSES):
            ax.text((i + 0.5) * col_w, combined.shape[0] + 6,
                    name.capitalize(), ha="center", va="top",
                    fontsize=9, color="#333")
    else:
        grid    = make_grid(images, nrow=n_classes, padding=3, normalize=False)
        grid_np = grid.permute(1, 2, 0).numpy()

        fig, ax = plt.subplots(figsize=(16, 2.2 * n_per_class))
        ax.imshow(np.clip(grid_np, 0, 1))
        ax.axis("off")

        img_w = grid_np.shape[1]
        col_w = img_w / n_classes
        for i, name in enumerate(CIFAR_CLASSES):
            ax.text((i + 0.5) * col_w, grid_np.shape[0] + 6,
                    name.capitalize(), ha="center", va="top",
                    fontsize=9, color="#333")

    ax.set_title(title, fontsize=13, pad=20)
    plt.tight_layout()
    path = Path(output_dir) / filename
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")
    return path


@torch.no_grad()
def save_denoising_progression(model, scheduler, vae, device,
                                class_idx, latent_size,
                                cfg_scale, ddim_steps, output_dir):
    class_name  = CIFAR_CLASSES[class_idx]
    label       = torch.tensor([class_idx], device=device)
    null_label  = torch.tensor([model.num_classes], device=device)

    step_size = scheduler.T // ddim_steps
    timesteps = list(reversed(range(0, scheduler.T, step_size)))
    snap_idx  = [0, len(timesteps)//5, 2*len(timesteps)//5,
                 3*len(timesteps)//5, 4*len(timesteps)//5,
                 len(timesteps)-1]

    x         = torch.randn(1, 4, latent_size, latent_size, device=device)
    snapshots = []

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

        if i in snap_idx:
            # Decode snapshot to pixels
            img = decode(vae, x)
            snapshots.append((t_val, ((img * 0.5 + 0.5).clamp(0, 1)).cpu()))

    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.5, 3))
    for i, (t_val, img) in enumerate(snapshots):
        img_np = img[0].permute(1, 2, 0).numpy()
        axes[i].imshow(np.clip(img_np, 0, 1))
        axes[i].set_title(f"t={t_val}", fontsize=9)
        axes[i].axis("off")

    plt.suptitle(
        f"Denoising in latent space — '{class_name}' "
        f"(CFG={cfg_scale}, DDIM {ddim_steps} steps)",
        fontsize=12, y=1.03)
    plt.tight_layout()
    path = Path(output_dir) / f"progression_{class_name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")


def save_cfg_comparison(model, scheduler, vae, device,
                         latent_size, ddim_steps, output_dir):
    print("\nGenerating CFG comparison...")
    n_per_class = 3
    labels = torch.arange(10).repeat_interleave(n_per_class).to(device)
    results = {}

    for scale in [1.0, 3.0, 5.0]:
        print(f"  CFG = {scale}...")
        results[scale] = generate(model, scheduler, vae, labels, device,
                                  latent_size, ddim_steps=ddim_steps,
                                  cfg_scale=scale)

    fig, axes = plt.subplots(3, 1, figsize=(18, 3 * n_per_class))
    labels_str = ["CFG = 1.0  (no guidance — baseline)",
                  "CFG = 3.0  (moderate guidance)",
                  "CFG = 5.0  (strong guidance)"]

    for row, (scale, lstr) in enumerate(zip([1.0, 3.0, 5.0], labels_str)):
        grid    = make_grid(results[scale], nrow=10, padding=3, normalize=False)
        grid_np = grid.permute(1, 2, 0).numpy()
        axes[row].imshow(np.clip(grid_np, 0, 1))
        axes[row].set_title(lstr, fontsize=11, loc="left", pad=6)
        axes[row].axis("off")

    plt.suptitle(
        "Classifier-Free Guidance ablation — Latent DiT on CIFAR-10\n"
        "Paper-exact: fixed sinusoidal pos embed, DiT-S/2, latent space",
        fontsize=12, y=1.02)
    plt.tight_layout()
    path = Path(output_dir) / "cfg_comparison.png"
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")


def main():
    args = parse_args()
    out  = Path(args.output_dir)
    out.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nPaper-exact Latent DiT — CIFAR-10 Inference")
    print(f"Device : {device}")
    print(f"CFG    : {args.cfg_scale}")
    print(f"DDIM   : {args.ddim_steps} steps\n")

    model, latent_size = load_model(args.checkpoint, device)
    scheduler = DDPMScheduler(num_timesteps=1000, schedule="cosine",
                              device=str(device))
    print("Loading VAE decoder...")
    vae = load_vae(device)

    # Load real CIFAR-10 reference images
    print("Loading real CIFAR-10 reference images...")
    real_images = get_real_samples(n_per_class=args.n_per_class,
                                   img_size=latent_size * 8)
    print(f"  {len(real_images)} real images loaded\n")

    # Main class grid — generated + real reference row
    n      = args.n_per_class
    labels = torch.arange(10).repeat_interleave(n).to(device)

    print(f"Generating {n*10} images...")
    images = generate(model, scheduler, vae, labels, device,
                      latent_size, args.ddim_steps, args.cfg_scale)

    save_class_grid(
        images, n, out,
        f"cifar10_latent_cfg{args.cfg_scale}_ddim{args.ddim_steps}.png",
        f"Paper-exact Latent DiT — CIFAR-10  |  "
        f"CFG={args.cfg_scale}  |  DDIM {args.ddim_steps} steps  |  "
        f"Fixed sinusoidal pos embed  (top row = real reference)",
        real_images=real_images,
    )

    # Denoising progressions
    print("\nGenerating denoising progressions...")
    for class_idx in [0, 5, 8]:  # airplane, dog, ship
        save_denoising_progression(
            model, scheduler, vae, device,
            class_idx, latent_size,
            args.cfg_scale, args.ddim_steps, out)

    # CFG comparison
    if args.compare:
        save_cfg_comparison(model, scheduler, vae, device,
                             latent_size, args.ddim_steps, out)

    print(f"\nAll outputs saved to: {out}/")
    print(f"\nPaper-exact implementation summary:")
    print(f"  VAE latent space    : CIFAR 32x32 → {latent_size*8}x{latent_size*8} → {latent_size}x{latent_size}x4 latent")
    print(f"  Positional embed    : fixed 2D sinusoidal (not learnable)")
    print(f"  Model config        : DiT-S/2 depth=12 hidden=384 heads=6")
    print(f"  Class conditioning  : 10 CIFAR classes + CFG")
    print(f"  Inference           : DDIM {args.ddim_steps} steps + CFG={args.cfg_scale}")


if __name__ == "__main__":
    main()
