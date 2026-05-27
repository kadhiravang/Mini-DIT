"""
train.py
--------
DiT Training Loop for BDD100K Road Scene Generation.

Training objective:
    At each step:
        1. Sample a random timestep t ~ Uniform(0, T)
        2. Add noise to the image: xt = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps
        3. Predict the noise: eps_theta(xt, t)
        4. Loss = MSE(eps, eps_theta) + 0.1 * boundary_loss

Key fixes applied (vs original):
    [FIX 1] Removed GradScaler — BF16 has FP32-range exponents, never overflows,
            so gradient scaling is unnecessary and adds noise to grad norms.
            We keep torch.autocast(bfloat16) for speed, but drop the scaler entirely.

    [FIX 2] Added EMA (Exponential Moving Average, decay=0.9999) following the
            DiT paper. The raw model trains via backprop; the EMA model accumulates
            a smooth copy of the weights. All inference and FID evaluation should
            use the EMA weights — they consistently produce better FID scores.

    [FIX 3] patch_size default changed 4 -> 2 to match DiT-S default in dit.py
            (patch=4 gives 256 tokens, patch=2 gives 1024 tokens — better quality)

    [FIX 4] dataset / data_root defaults updated to bdd100k

Resume from existing checkpoint:
    python train.py --resume checkpoints/ddpm_latest.pt
    (EMA cold-starts from current model weights — no epochs wasted)

Run fresh:
    python train.py \
        --dataset bdd100k \
        --data_root data/bdd100k \
        --model DiT-S \
        --patch_size 2 \
        --image_size 64 \
        --epochs 200
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
# [FIX 2] EMA via PyTorch's built-in AveragedModel — no extra dependencies
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from noise_scheduler import DDPMScheduler
from unet import UNet
from dit import DiT_S, DiT_B, DiT_L
from dataset import get_dataloader, denormalize


# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Train DiT on BDD100K road scenes")

    # Data
    # [FIX 4] Default dataset changed to bdd100k
    parser.add_argument("--dataset",     type=str, default="bdd100k",
                        choices=["kitti", "bdd100k"])
    parser.add_argument("--data_root",   type=str, default="data/bdd100k",
                        help="Path to dataset root")
    parser.add_argument("--image_size",  type=int, default=64,
                        help="Training image size (64 for DiT-S, 128 for DiT-B)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit dataset size for fast test runs (e.g. 20000)")

    # Model
    parser.add_argument("--model",         type=str, default="DiT-S",
                        choices=["UNet", "DiT-S", "DiT-B", "DiT-L"])
    # [FIX 3] patch_size default changed from 4 to 2
    parser.add_argument("--patch_size",    type=int, default=2,
                        help="DiT patch size. 2=1024 tokens (better quality), 4=256 tokens (faster)")
    parser.add_argument("--base_channels", type=int, default=64,
                        help="UNet only: base channel width")
    parser.add_argument("--time_emb_dim",  type=int, default=256,
                        help="UNet only: timestep embedding dim")

    # Diffusion
    parser.add_argument("--num_timesteps", type=int,   default=1000)
    parser.add_argument("--beta_start",    type=float, default=1e-4)
    parser.add_argument("--beta_end",      type=float, default=0.02)
    parser.add_argument("--schedule",      type=str,   default="cosine",
                        choices=["linear", "cosine"])

    # Training
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch_size",  type=int,   default=16)
    parser.add_argument("--lr",          type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int,   default=4)
    parser.add_argument("--accum_steps", type=int,   default=4,
                        help="Gradient accumulation. Effective batch = batch x accum.")

    # EMA
    # [FIX 2] EMA decay flag — paper uses 0.9999
    parser.add_argument("--ema_decay",   type=float, default=0.9999,
                        help="EMA decay rate (paper uses 0.9999). Higher = slower update.")

    # Checkpointing
    parser.add_argument("--save_dir",   type=str, default="checkpoints")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--resume",     type=str, default=None,
                        help="Path to checkpoint. Auto-detects ddpm_latest.pt if not set.")

    # Mixed precision
    # [FIX 1] use_amp now only controls torch.autocast — GradScaler is gone
    parser.add_argument("--use_amp", action="store_true", default=True,
                        help="Use BF16 autocast (no GradScaler — not needed for BF16)")

    return parser.parse_args()


# ── Boundary loss (your original contribution) ────────────────────────────────
def boundary_loss(pred_noise, patch_size):
    """
    Penalizes discontinuities at patch boundaries in the predicted noise.
    Reduces grid/block artifacts in generated images.
    Weight: 0.1 * boundary_loss added to MSE.
    """
    loss = pred_noise.new_tensor(0.0)
    if pred_noise.shape[2] > patch_size:
        h_edge = pred_noise[:, :, patch_size-1:-1:patch_size, :]
        h_next = pred_noise[:, :, patch_size::patch_size, :]
        min_h = min(h_edge.shape[2], h_next.shape[2])
        if min_h > 0:
            loss = loss + F.mse_loss(h_edge[:, :, :min_h, :], h_next[:, :, :min_h, :])
    if pred_noise.shape[3] > patch_size:
        v_edge = pred_noise[:, :, :, patch_size-1:-1:patch_size]
        v_next = pred_noise[:, :, :, patch_size::patch_size]
        min_v = min(v_edge.shape[3], v_next.shape[3])
        if min_v > 0:
            loss = loss + F.mse_loss(v_edge[:, :, :, :min_v], v_next[:, :, :, :min_v])
    return loss


# ── Single training step ──────────────────────────────────────────────────────
def train_step(model, scheduler, batch, optimizer, device, use_amp,
               accum_steps=1, step_idx=0):
    """
    One training step with gradient accumulation.

    [FIX 1] GradScaler removed entirely.
    BF16 (bfloat16) has the same exponent range as FP32 — it cannot underflow
    the way FP16 does. GradScaler exists solely to fix FP16 underflow.
    Using it with BF16 adds unnecessary overhead and can interfere with
    gradient norm clipping. We keep torch.autocast for speed, drop the scaler.
    """
    batch = batch.to(device)
    t = torch.randint(0, scheduler.T, (batch.shape[0],), device=device).long()
    xt, noise = scheduler.forward_diffusion(batch, t)

    # BF16 autocast for speed — no scaler needed
    device_type = device.type if hasattr(device, "type") else "cuda"
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
        predicted_noise = model(xt, t)
        mse = F.mse_loss(predicted_noise, noise)
        patch_size = getattr(model, "patch_size", None)
        if patch_size is not None:
            b_loss = boundary_loss(predicted_noise, patch_size)
            loss = mse + 0.1 * b_loss
        else:
            loss = mse
        # Scale by accum_steps so gradients average correctly across accumulation
        loss = loss / accum_steps

    # [FIX 1] Plain backward — no scaler.scale()
    loss.backward()

    # Update weights every accum_steps steps
    if (step_idx + 1) % accum_steps == 0:
        # [FIX 1] Plain clip + step — no scaler.unscale_() or scaler.step()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

    return loss.item() * accum_steps  # Return unscaled loss for logging


# ── Main training loop ────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  DiT Training — BDD100K Road Scene Generation")
    print(f"{'='*60}")
    print(f"  Device      : {device}")
    if device.type == "cuda":
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM        : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Model       : {args.model} | patch={args.patch_size}")
    print(f"  Image size  : {args.image_size}x{args.image_size}")
    print(f"  Batch size  : {args.batch_size} | Accum: {args.accum_steps} "
          f"(eff. batch={args.batch_size * args.accum_steps})")
    print(f"  BF16 autocast: {args.use_amp} | GradScaler: REMOVED (not needed for BF16)")
    print(f"  EMA decay   : {args.ema_decay}")
    print(f"{'='*60}\n")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    Path("samples").mkdir(exist_ok=True)

    # ── Noise scheduler ───────────────────────────────────────────────────
    scheduler = DDPMScheduler(
        num_timesteps=args.num_timesteps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        schedule=args.schedule,
        device=str(device),
    )

    # ── Build model ───────────────────────────────────────────────────────
    if args.model == "DiT-S":
        model = DiT_S(img_size=args.image_size, patch_size=args.patch_size).to(device)
    elif args.model == "DiT-B":
        model = DiT_B(img_size=args.image_size, patch_size=args.patch_size).to(device)
    elif args.model == "DiT-L":
        model = DiT_L(img_size=args.image_size, patch_size=args.patch_size).to(device)
    else:
        model = UNet(
            in_channels=3,
            base_channels=args.base_channels,
            time_emb_dim=args.time_emb_dim,
        ).to(device)

    # ── [FIX 2] EMA model ─────────────────────────────────────────────────
    # AveragedModel wraps the base model and maintains a smoothed copy.
    # decay=0.9999 means each update: ema = 0.9999*ema + 0.0001*model
    # The base model trains normally; EMA accumulates the smooth version.
    # At inference/evaluation time: always use ema_model, not model.
    ema_model = AveragedModel(
        model,
        multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)
    )
    print(f"[EMA] Initialized with decay={args.ema_decay}")

    # ── Dataloader ────────────────────────────────────────────────────────
    loader = get_dataloader(
        root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dataset=args.dataset,
        max_samples=args.max_samples,
    )

    # ── Optimizer and LR scheduler ────────────────────────────────────────
    optimizer    = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler_lr = CosineAnnealingLR(optimizer, T_max=args.epochs)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")

    # ── Resume logic ──────────────────────────────────────────────────────
    start_epoch  = 0
    loss_history = []
    best_loss    = float("inf")

    def _find_latest_checkpoint(d):
        latest = d / "ddpm_latest.pt"
        if latest.exists():
            return latest
        ckpts = sorted(d.glob("ddpm_epoch_*.pt"))
        return ckpts[-1] if ckpts else None

    resume_path = Path(args.resume) if args.resume else _find_latest_checkpoint(save_dir)

    if resume_path and resume_path.exists():
        print(f"{'Auto-r' if not args.resume else 'R'}esuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "lr_scheduler" in ckpt:
            scheduler_lr.load_state_dict(ckpt["lr_scheduler"])
        start_epoch  = ckpt["epoch"] + 1
        loss_history = ckpt.get("loss_history", [])
        best_loss    = ckpt.get("best_loss", float("inf"))

        # [FIX 2] EMA resume:
        # If checkpoint has saved EMA weights, load them.
        # Otherwise cold-start EMA from current model weights — still useful
        # for all remaining epochs, just without the history of earlier epochs.
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
            print(f"[EMA] Resumed EMA weights from checkpoint")
        else:
            # Cold-start: copy current model weights into EMA
            ema_model.update_parameters(model)
            print(f"[EMA] Cold-started EMA from current model weights "
                  f"(no EMA history in checkpoint — this is fine)")

        print(f"Resumed from epoch {start_epoch} | Best loss: {best_loss:.4f}\n")
    else:
        print("Starting fresh training run.\n")

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_losses = []
        t0 = time.time()

        optimizer.zero_grad()

        for step, batch in enumerate(loader):
            loss = train_step(
                model, scheduler, batch, optimizer,
                device, args.use_amp,
                accum_steps=args.accum_steps,
                step_idx=step,
            )
            epoch_losses.append(loss)

            # [FIX 2] Update EMA after every optimizer step
            if (step + 1) % args.accum_steps == 0:
                ema_model.update_parameters(model)

            log_every = max(20, args.accum_steps * 5)
            if step % log_every == 0:
                print(f"  Epoch [{epoch+1}/{args.epochs}] "
                      f"Step [{step+1}/{len(loader)}] "
                      f"Loss: {loss:.4f}")

        # ── Epoch summary ──────────────────────────────────────────────────
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        elapsed  = time.time() - t0
        loss_history.append(avg_loss)
        scheduler_lr.step()

        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        print(f"\nEpoch {epoch+1}/{args.epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"Best: {best_loss:.4f} {'⭐ NEW BEST' if is_best else ''} | "
              f"Time: {elapsed:.1f}s | "
              f"LR: {scheduler_lr.get_last_lr()[0]:.2e}\n")

        # ── Checkpoint dict ────────────────────────────────────────────────
        # [FIX 2] Save both model weights AND ema_model weights.
        # At inference time, load ema_model for generation (better FID).
        # Load model if you want to resume training.
        ckpt_dict = {
            "epoch":        epoch,
            "model":        model.state_dict(),
            "ema_model":    ema_model.state_dict(),      # [FIX 2] NEW
            "optimizer":    optimizer.state_dict(),
            "lr_scheduler": scheduler_lr.state_dict(),
            "args":         {**vars(args), "patch_size": getattr(model, "patch_size", None)},
            "loss_history": loss_history,
            "best_loss":    best_loss,
            "avg_loss":     avg_loss,
        }

        if is_best:
            best_path = save_dir / "ddpm_best.pt"
            torch.save(ckpt_dict, best_path)
            print(f"  ⭐ Best model + EMA saved → {best_path}")

        # Atomic latest checkpoint (tmp → rename prevents corruption on crash)
        latest_tmp  = save_dir / "ddpm_latest.tmp"
        latest_path = save_dir / "ddpm_latest.pt"
        torch.save(ckpt_dict, latest_tmp)
        latest_tmp.replace(latest_path)

        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            ckpt_path = save_dir / f"ddpm_epoch_{epoch+1:04d}.pt"
            torch.save(ckpt_dict, ckpt_path)
            print(f"  Saved periodic checkpoint → {ckpt_path}")
            _save_loss_curve(loss_history, save_dir / "loss_curve.png")

    print("\nTraining complete!")
    print(f"  ⭐ Best model  : {save_dir}/ddpm_best.pt")
    print(f"  🔄 Latest ckpt : {save_dir}/ddpm_latest.pt")
    print(f"  📈 Loss curve  : {save_dir}/loss_curve.png")
    print(f"\nTo generate road scenes (use EMA weights):")
    print(f"  python inference.py --checkpoint {save_dir}/ddpm_best.pt --use_ema --save_gif")


# ── Loss curve plotting ───────────────────────────────────────────────────────
def _save_loss_curve(losses, path):
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 4))
        plt.plot(losses, color="#2196F3", linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("DiT Training Loss — BDD100K Road Scenes")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=100)
        plt.close()
    except Exception:
        pass


if __name__ == "__main__":
    args = parse_args()
    train(args)