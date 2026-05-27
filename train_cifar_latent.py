"""
train_cifar_latent.py
---------------------
Paper-exact DiT on CIFAR-10 using latent space.

What makes this paper-exact:
  1. Latent diffusion via SD VAE (stabilityai/sd-vae-ft-mse)
  2. Fixed 2D sinusoidal positional embeddings (not learnable)
  3. Class conditioning + CFG training (10% null label dropout)
  4. DiT-S/2 config: depth=12, hidden=384, heads=6, patch=2
  5. EMA decay=0.9999
  6. AdamW lr=1e-4, cosine schedule
  7. MSE noise prediction loss on latents

Speed optimization:
  All 60K CIFAR images are pre-encoded to latents ONCE (~2 min),
  cached to disk, then loaded directly each epoch. This drops
  epoch time from ~215s to ~15s.

Pipeline:
  CIFAR 32x32 -> resize 64x64 -> VAE -> 8x8x4 latent -> patch=2
  -> 16 tokens -> DiT-S/2 -> MSE loss -> VAE decode -> 64x64 image

Run:
    python train_cifar_latent.py
"""

import platform
import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

from noise_scheduler import DDPMScheduler
from dit import DiT_S
from vae_utils import load_vae, encode, decode

CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=500)
    p.add_argument("--batch_size", type=int,   default=128)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--img_size",   type=int,   default=64,
                   help="Resize CIFAR before VAE. 64->8x8 latent (default)")
    p.add_argument("--save_dir",   type=str,   default="checkpoints_cifar_latent")
    p.add_argument("--sample_dir", type=str,   default="samples_cifar_latent")
    p.add_argument("--save_every", type=int,   default=10)
    p.add_argument("--resume",     type=str,   default=None)
    return p.parse_args()


def strip(sd):
    return {k.replace("_orig_mod.", "").replace("module.", ""): v
            for k, v in sd.items() if not k.startswith("n_averaged")}


# ── Pre-encode all CIFAR images to latents once ───────────────────────────────

def precompute_latents(vae, img_size, device,
                       cache_dir="data/cifar10_latents"):
    """
    Encode all 60K CIFAR-10 images to latents once, cache to disk.
    First run: ~2 min. All subsequent runs: instant load from cache.
    Cache size: ~61MB (tiny).
    """
    cache_dir   = Path(cache_dir)
    latent_file = cache_dir / f"latents_{img_size}.pt"
    label_file  = cache_dir / f"labels_{img_size}.pt"

    if latent_file.exists() and label_file.exists():
        print(f"Loading cached latents ({img_size}px)...")
        latents = torch.load(latent_file, weights_only=True)
        labels  = torch.load(label_file,  weights_only=True)
        print(f"  {len(latents):,} latents {tuple(latents[0].shape)} loaded\n")
        return TensorDataset(latents, labels)

    print("Pre-encoding CIFAR-10 to latents (one-time, ~2 min)...")
    cache_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.CIFAR10(root="data/cifar10", train=True,
                               download=True, transform=transform)
    loader  = DataLoader(dataset, batch_size=64, shuffle=False,
                         num_workers=4, pin_memory=True)

    all_latents, all_labels = [], []
    vae = vae.to(device)

    for i, (imgs, lbls) in enumerate(loader):
        with torch.no_grad():
            lats = encode(vae, imgs.to(device)).cpu()
        all_latents.append(lats)
        all_labels.append(lbls)
        print(f"  {min((i+1)*256, len(dataset)):,}/{len(dataset):,}", end="\r")

    latents = torch.cat(all_latents)
    labels  = torch.cat(all_labels)
    torch.save(latents, latent_file)
    torch.save(labels,  label_file)
    sz = latent_file.stat().st_size / 1e6
    print(f"\n  Saved {len(latents):,} latents → {cache_dir}  ({sz:.1f} MB)")
    print(f"  Latent shape: {tuple(latents[0].shape)}\n")
    return TensorDataset(latents, labels)


# ── Sample grid generation ────────────────────────────────────────────────────

@torch.no_grad()
def generate_sample_grid(model, vae, scheduler, device,
                         epoch, sample_dir, latent_size):
    """Generate 4 samples per class using DDIM + CFG=4."""
    model.eval()
    vae = vae.to(device)

    n_per_class = 4
    total       = n_per_class * 10
    labels      = torch.arange(10).repeat_interleave(n_per_class).to(device)
    null_labels = torch.full_like(labels, 10)

    step_size = scheduler.T // 50
    timesteps = list(reversed(range(0, scheduler.T, step_size)))
    x = torch.randn(total, 4, latent_size, latent_size, device=device)

    for i, t_val in enumerate(timesteps):
        t = torch.full((total,), t_val, device=device, dtype=torch.long)
        pred_cond   = model(x, t, labels,      training=False)
        pred_uncond = model(x, t, null_labels, training=False)
        pred = pred_uncond + 4.0 * (pred_cond - pred_uncond)

        alpha_t  = scheduler.alpha_cumprod[t_val]
        alpha_t1 = (scheduler.alpha_cumprod[timesteps[i+1]]
                    if i+1 < len(timesteps)
                    else torch.tensor(1.0, device=device))
        x0 = ((x - (1-alpha_t).sqrt() * pred) / alpha_t.sqrt()).clamp(-1, 1)
        x  = alpha_t1.sqrt() * x0 + (1-alpha_t1).sqrt() * pred

    images = decode(vae, x)
    images = (images * 0.5 + 0.5).clamp(0, 1)

    grid = make_grid(images, nrow=10, padding=2, normalize=False)
    path = Path(sample_dir) / f"epoch_{epoch:04d}.png"
    save_image(grid, path)
    print(f"  Sample grid: {path}")

    vae = vae.cpu()
    torch.cuda.empty_cache()
    return path


# ── Train step ────────────────────────────────────────────────────────────────

def train_step(model, scheduler, latents, labels, optimizer,
               scaler, device, use_amp):
    # Latents are pre-encoded — no VAE call here
    latents = latents.to(device)
    labels  = labels.to(device)
    t = torch.randint(0, scheduler.T, (latents.shape[0],),
                      device=device).long()
    xt, noise = scheduler.forward_diffusion(latents, t)

    with torch.autocast(device_type='cuda', dtype=torch.float16,
                        enabled=use_amp):
        predicted_noise = model(xt, t, labels, training=True)
        loss = F.mse_loss(predicted_noise, noise)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    return loss.item()


# ── Main ──────────────────────────────────────────────────────────────────────

def train(args):
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir   = Path(args.save_dir)
    sample_dir = Path(args.sample_dir)
    save_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)

    latent_size = args.img_size // 8   # VAE downsamples 8x

    print(f"\n{'='*60}")
    print(f"  Paper-exact Latent DiT  —  CIFAR-10")
    print(f"{'='*60}")
    print(f"  GPU         : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  Image size  : {args.img_size}x{args.img_size} (CIFAR upsampled)")
    print(f"  Latent size : {latent_size}x{latent_size}  (VAE /8)")
    print(f"  Tokens      : {(latent_size//2)**2}  (patch=2)")
    print(f"  Model       : DiT-S/2  depth=12 hidden=384 heads=6")
    print(f"  Pos embed   : fixed 2D sinusoidal  (paper-exact)")
    print(f"  CFG dropout : 10% null labels during training")
    print(f"  Batch       : {args.batch_size}")
    print(f"{'='*60}\n")

    # Load VAE — only needed for pre-encoding + sample generation
    print("Loading VAE...")
    vae = load_vae(device)

    # Pre-encode all images once, then move VAE to CPU
    latent_dataset = precompute_latents(vae, args.img_size, device)
    vae = vae.cpu()
    torch.cuda.empty_cache()
    print("VAE moved to CPU — VRAM freed for DiT\n")

    num_workers = 0 if platform.system() == "Windows" else 2
    pin_memory  = platform.system() != "Windows"
    loader = DataLoader(
        latent_dataset,
        batch_size  = args.batch_size,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = True,
    )
    print(f"Dataloader: {len(latent_dataset):,} latents "
          f"| {len(loader)} batches/epoch\n")

    # Build DiT-S/2 — paper-exact config
    scheduler = DDPMScheduler(num_timesteps=1000, schedule="cosine",
                              device=str(device))
    model = DiT_S(
        img_size      = latent_size,
        patch_size    = 2,
        in_channels   = 4,
        num_classes   = 10,
        label_dropout = 0.1,
    ).to(device)

    ema_model  = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9999))
    optimizer  = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched_lr   = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler     = torch.amp.GradScaler('cuda')
    use_amp    = device.type == "cuda"

    start_epoch  = 0
    loss_history = []
    best_loss    = float("inf")

    # Resume
    resume_path = (Path(args.resume) if args.resume
                   else save_dir / "dit_cifar_latent_latest.pt")
    if resume_path.exists():
        print(f"Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(strip(ckpt["model"]))
        # optimizer state not saved — restarts fresh (fine for CIFAR)
        if "lr_scheduler" in ckpt:
            sched_lr.load_state_dict(ckpt["lr_scheduler"])
        start_epoch  = ckpt["epoch"] + 1
        loss_history = ckpt.get("loss_history", [])
        best_loss    = ckpt.get("best_loss", float("inf"))
        if "ema_model" in ckpt:
            ema_state = strip(ckpt["ema_model"])
            if not any(k.startswith("module.") for k in ema_state.keys()):
                ema_state = {"module." + k: v for k, v in ema_state.items()}
                ema_state["n_averaged"] = torch.tensor(0)
            ema_model.load_state_dict(ema_state)
            print("[EMA] Loaded")
        else:
            ema_model.update_parameters(model)
        print(f"Resumed epoch {start_epoch} | Best loss: {best_loss:.4f}\n")
    else:
        # Loud warning — prevents accidental overwrite of good checkpoints
        best_exists = (save_dir / "dit_cifar_latent_best.pt").exists()
        if best_exists:
            print(f"\n{'!'*60}")
            print(f"  WARNING: No resume checkpoint found at {resume_path}")
            print(f"  BUT dit_cifar_latent_best.pt EXISTS in {save_dir}!")
            print(f"  Starting fresh will OVERWRITE your best checkpoint!")
            print(f"  Run with: --resume {save_dir}/dit_cifar_latent_best.pt")
            print(f"{'!'*60}\n")
            raise SystemExit("Aborting to protect existing checkpoint.")
        print("Starting fresh — no existing checkpoint found.\n")

    if platform.system() != "Windows":
        model = torch.compile(model, mode="default")
        print("[torch.compile] Enabled\n")
    else:
        print("[torch.compile] Skipped — Windows\n")

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_losses = []
        t0 = time.time()
        optimizer.zero_grad()

        for latents, labels in loader:
            loss = train_step(model, scheduler, latents, labels,
                              optimizer, scaler, device, use_amp)
            epoch_losses.append(loss)
            ema_model.update_parameters(model)

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        loss_history.append(avg_loss)
        sched_lr.step()
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"Best: {best_loss:.4f} {'BEST' if is_best else ''} | "
              f"Time: {time.time()-t0:.0f}s | "
              f"LR: {sched_lr.get_last_lr()[0]:.2e}")

        ckpt_dict = {
            "epoch":        epoch,
            "model":        model.state_dict(),
            "ema_model":    ema_model.state_dict(),
            # optimizer state omitted — saves ~400MB per checkpoint
            # optimizer restarts fresh on resume (acceptable for CIFAR)
            "lr_scheduler": sched_lr.state_dict(),
            "loss_history": loss_history,
            "best_loss":    best_loss,
            "args":         vars(args),
            "config": {
                "latent_size": latent_size,
                "img_size":    args.img_size,
                "num_classes": 10,
                "patch_size":  2,
            },
        }
        # Always save latest — safe resume even if session dies mid-epoch
        tmp = save_dir / "dit_cifar_latent_latest.tmp"
        torch.save(ckpt_dict, tmp)
        tmp.replace(save_dir / "dit_cifar_latent_latest.pt")

        # Save best — safety guard prevents overwriting good ckpt with bad epoch 1
        if is_best:
            if epoch == 0 and avg_loss > 0.8:
                print(f"  WARNING: Suspiciously high loss on epoch 1 ({avg_loss:.4f})")
                print(f"  Not saving as best — may be accidental fresh start")
            else:
                torch.save(ckpt_dict, save_dir / "dit_cifar_latent_best.pt")
                print(f"  Best checkpoint saved: loss {best_loss:.4f}")

        if (epoch+1) % args.save_every == 0 or (epoch+1) == args.epochs:
            sample_model = DiT_S(img_size=latent_size, patch_size=2,
                                 in_channels=4, num_classes=10).to(device)
            sample_model.load_state_dict(
                strip(ema_model.state_dict()), strict=False)
            generate_sample_grid(sample_model, vae, scheduler, device,
                                 epoch+1, sample_dir, latent_size)
            del sample_model
            torch.cuda.empty_cache()
            _save_loss_curve(loss_history,
                             save_dir / "loss_curve_cifar_latent.png")

    print(f"\nTraining complete!")
    print(f"  Best: {save_dir}/dit_cifar_latent_best.pt")
    print(f"\nTo generate: python inference_cifar_latent.py")


def _save_loss_curve(losses, path):
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(losses, color="#2196F3", linewidth=2,
                label="CIFAR-10 latent MSE loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Paper-exact Latent DiT — CIFAR-10")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=100)
        plt.close()
    except Exception:
        pass


if __name__ == "__main__":
    args = parse_args()
    train(args)