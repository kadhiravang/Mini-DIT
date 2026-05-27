"""
train_mnist.py
--------------
Train class-conditional DiT on MNIST.

MNIST is used to demonstrate the DiT architecture works correctly.
Class conditioning (digit 0-9) makes the task much easier than
unconditional BDD100K generation — results are visible in ~50 epochs.

Run:
    python train_mnist.py

Outputs:
    checkpoints_mnist/dit_mnist_best.pt
    checkpoints_mnist/dit_mnist_latest.pt
    checkpoints_mnist/loss_curve_mnist.png
    samples_mnist/epoch_XXXX.png   (sample grid every 10 epochs)
"""

import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

from noise_scheduler import DDPMScheduler
from dit_conditional import DiT_MNIST

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",      type=int,   default=500)
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--save_dir",    type=str,   default="checkpoints_mnist")
    p.add_argument("--sample_dir",  type=str,   default="samples_mnist")
    p.add_argument("--save_every",  type=int,   default=10)
    p.add_argument("--resume",      type=str,   default=None)
    return p.parse_args()


@torch.no_grad()
def generate_sample_grid(model, scheduler, device, epoch, sample_dir):
    """
    Generate 4 samples per digit (0–9) = 40 images in a neat grid.
    Saved every save_every epochs so you can watch quality improve.
    """
    model.eval()
    n_per_class = 4
    n_classes   = 10
    total       = n_per_class * n_classes

    # Create labels: [0,0,0,0, 1,1,1,1, ..., 9,9,9,9]
    labels = torch.arange(n_classes).repeat_interleave(n_per_class).to(device)

    x = torch.randn(total, 1, 28, 28, device=device)

    for t_val in reversed(range(scheduler.T)):
        t = torch.full((total,), t_val, device=device, dtype=torch.long)
        pred_noise = model(x, t, labels, training=False)
        x = scheduler.reverse_step(pred_noise, t, x)

    # Denormalize: [-1,1] → [0,1]
    x = (x * 0.5 + 0.5).clamp(0, 1)

    # Save grid: 10 columns (one per digit), 4 rows
    grid = make_grid(x, nrow=n_classes, padding=2, normalize=False)
    path = Path(sample_dir) / f"epoch_{epoch:04d}.png"
    save_image(grid, path)
    print(f"  Sample grid saved: {path}")
    return path


def train_step(model, scheduler, batch, labels, optimizer, scaler, device, use_amp):
    batch  = batch.to(device)
    labels = labels.to(device)
    t      = torch.randint(0, scheduler.T, (batch.shape[0],), device=device).long()
    xt, noise = scheduler.forward_diffusion(batch, t)

    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
        predicted_noise = model(xt, t, labels, training=True)
        loss = F.mse_loss(predicted_noise, noise)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    return loss.item()


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir   = Path(args.save_dir)
    sample_dir = Path(args.sample_dir)
    save_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)

    print(f"\n{'='*56}")
    print(f"  Class-conditional DiT — MNIST Digit Generation")
    print(f"{'='*56}")
    print(f"  Device   : {device}")
    if device.type == "cuda":
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  Epochs   : {args.epochs} | Batch: {args.batch_size}")
    print(f"  Purpose  : Validate DiT architecture on a small dataset")
    print(f"{'='*56}\n")

    # ── MNIST DataLoader ───────────────────────────────────────────────────
    # Normalize to [-1, 1] to match DDPM convention
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    dataset = datasets.MNIST(root="data/mnist", train=True,
                             download=True, transform=transform)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True)
    print(f"MNIST: {len(dataset):,} training images loaded\n")

    # ── Model + scheduler ──────────────────────────────────────────────────
    scheduler = DDPMScheduler(
        num_timesteps=1000, schedule="cosine", device=str(device))

    model     = DiT_MNIST().to(device)
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9999))

    optimizer  = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched_lr   = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler     = torch.amp.GradScaler('cuda')  # ← add this line
    use_amp    = device.type == "cuda"

    # Check if GPU supports bfloat16
    use_amp = device.type == "cuda"

    start_epoch  = 0
    loss_history = []
    best_loss    = float("inf")

    # ── Resume ─────────────────────────────────────────────────────────────
    resume_path = (Path(args.resume) if args.resume
                   else save_dir / "dit_mnist_latest.pt")

    if resume_path.exists():
        print(f"Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)

        # Strip torch.compile prefix if present
        def strip(sd):
            return {k.replace("_orig_mod.", "").replace("module.", ""): v
                    for k, v in sd.items()
                    if not k.startswith("n_averaged")}

        model.load_state_dict(strip(ckpt["model"]))
        optimizer.load_state_dict(ckpt["optimizer"])
        if "lr_scheduler" in ckpt:
            sched_lr.load_state_dict(ckpt["lr_scheduler"])
        start_epoch  = ckpt["epoch"] + 1
        loss_history = ckpt.get("loss_history", [])
        best_loss    = ckpt.get("best_loss", float("inf"))
        if "ema_model" in ckpt:
            # EMA checkpoint has plain keys, AveragedModel needs module. prefix
            ema_state = ckpt["ema_model"]
            # Add module. prefix back if missing
            if not any(k.startswith("module.") for k in ema_state.keys()):
                ema_state = {"module." + k: v for k, v in ema_state.items()}
                ema_state["n_averaged"] = torch.tensor(0)
            ema_model.load_state_dict(ema_state)
            print("[EMA] Loaded from checkpoint")
        else:
            ema_model.update_parameters(model)
        print(f"Resumed epoch {start_epoch} | Best loss: {best_loss:.4f}\n")
    else:
        print("Starting fresh training run.\n")

    import platform
    if platform.system() != "Windows":
        model = torch.compile(model, mode="default")
        print("[torch.compile] Enabled")
    else:
        print("[torch.compile] Skipped — not supported on Windows (Triton missing)")

    transform = transforms.Compose([
    transforms.Resize((32, 32)),   # upsample 28→32 for cleaner patches
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
    ])

    # ── Training loop ──────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_losses = []
        t0 = time.time()
        optimizer.zero_grad()

        for batch_imgs, batch_labels in loader:
            loss = train_step(model, scheduler, batch_imgs, batch_labels,
                              optimizer, scaler, device, use_amp)  # ← add scaler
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

        # Save checkpoint
        ckpt_dict = {
            "epoch":        epoch,
            "model":        model.state_dict(),
            "ema_model":    ema_model.state_dict(),
            "optimizer":    optimizer.state_dict(),
            "lr_scheduler": sched_lr.state_dict(),
            "loss_history": loss_history,
            "best_loss":    best_loss,
            "args":         vars(args),
        }
        if is_best:
            torch.save(ckpt_dict, save_dir / "dit_mnist_best.pt")
        tmp = save_dir / "dit_mnist_latest.tmp"
        torch.save(ckpt_dict, tmp)
        tmp.replace(save_dir / "dit_mnist_latest.pt")

        # Generate samples every save_every epochs
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            # Load EMA weights for sampling
            def strip(sd):
                return {k.replace("_orig_mod.", "").replace("module.", ""): v
                        for k, v in sd.items()
                        if not k.startswith("n_averaged")}

            # Temporarily load EMA weights for inference
            sample_model = DiT_MNIST().to(device)
            sample_model.load_state_dict(strip(ema_model.state_dict()), strict=False)
            generate_sample_grid(sample_model, scheduler, device,
                                 epoch + 1, sample_dir)
            del sample_model
            torch.cuda.empty_cache()

            _save_loss_curve(loss_history, save_dir / "loss_curve_mnist.png")

    print(f"\nTraining complete!")
    print(f"  Best checkpoint : {save_dir}/dit_mnist_best.pt")
    print(f"  Sample grids    : {sample_dir}/")
    print(f"\nTo generate comparison:")
    print(f"  python inference_compare.py "
          f"--mnist_checkpoint {save_dir}/dit_mnist_best.pt "
          f"--bdd_checkpoint checkpoints/ddpm_best.pt")


def _save_loss_curve(losses, path):
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(losses, color="#2196F3", linewidth=2, label="MNIST MSE loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Class-conditional DiT — MNIST Training Loss")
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
