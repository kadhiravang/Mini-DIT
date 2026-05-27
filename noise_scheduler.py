"""
noise_scheduler.py
------------------
Implements the forward (add noise) and reverse (denoise) diffusion process
for DDPM (Ho et al., 2020).

Forward process:  x0 (clean image) → xT (pure noise)
Reverse process:  xT (pure noise)  → x0 (generated image)
"""

import torch
import numpy as np


class DDPMScheduler:
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
        device: str = "cpu",
    ):
        """
        Args:
            num_timesteps : Total diffusion steps T (paper uses 1000)
            beta_start    : Starting noise variance
            beta_end      : Ending noise variance
            schedule      : 'linear' or 'cosine' noise schedule
            device        : torch device
        """
        self.T = num_timesteps
        self.device = device

        # ── Build beta schedule ────────────────────────────────────────────
        if schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        elif schedule == "cosine":
            self.betas = self._cosine_schedule(num_timesteps).to(device)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        # ── Precompute constants used in forward/reverse steps ─────────────
        self.alphas = 1.0 - self.betas                          # αt
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱt = ∏αs
        self.alpha_cumprod_prev = torch.cat(                    # ᾱ(t-1)
            [torch.tensor([1.0], device=device), self.alpha_cumprod[:-1]]
        )

        # √ᾱt  and  √(1 - ᾱt)  — used in forward process
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)

        # Used in reverse process to compute the mean
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # Posterior variance β̃t = βt * (1 - ᾱ(t-1)) / (1 - ᾱt)
        self.posterior_variance = (
            self.betas
            * (1.0 - self.alpha_cumprod_prev)
            / (1.0 - self.alpha_cumprod)
        )

    # ── Cosine schedule (Nichol & Dhariwal, 2021) ─────────────────────────
    @staticmethod
    def _cosine_schedule(num_timesteps: int, s: float = 0.008):
        steps = num_timesteps + 1
        t = torch.linspace(0, num_timesteps, steps)
        f = torch.cos(((t / num_timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alpha_cumprod = f / f[0]
        betas = 1 - (alpha_cumprod[1:] / alpha_cumprod[:-1])
        return torch.clamp(betas, min=1e-4, max=0.999)

    # ── Helper: extract value at timestep t for a batch ───────────────────
    def _extract(self, a: torch.Tensor, t: torch.Tensor, shape):
        """
        Gather values from tensor `a` at indices `t`, then reshape
        to broadcast against tensors of shape `shape` (B, C, H, W).
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(shape) - 1)))

    # ══════════════════════════════════════════════════════════════════════
    # FORWARD PROCESS  q(xt | x0)
    # xt = √ᾱt * x0  +  √(1 - ᾱt) * ε,   ε ~ N(0, I)
    # ══════════════════════════════════════════════════════════════════════
    def forward_diffusion(self, x0: torch.Tensor, t: torch.Tensor):
        """
        Add noise to a clean image x0 to get the noisy image xt.

        Args:
            x0 : Clean images  (B, C, H, W), values in [-1, 1]
            t  : Timesteps     (B,)

        Returns:
            xt      : Noisy image at timestep t
            noise   : The Gaussian noise that was added (this is the training target)
        """
        noise = torch.randn_like(x0)

        sqrt_alpha_cumprod_t = self._extract(self.sqrt_alpha_cumprod, t, x0.shape)
        sqrt_one_minus_t     = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x0.shape)

        xt = sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_t * noise
        return xt, noise

    # ══════════════════════════════════════════════════════════════════════
    # REVERSE PROCESS  p(x(t-1) | xt)
    # One denoising step: given xt and the predicted noise, compute x(t-1)
    # ══════════════════════════════════════════════════════════════════════
    @torch.no_grad()
    def reverse_step(
        self,
        model_output: torch.Tensor,
        t: torch.Tensor,
        xt: torch.Tensor,
    ):
        """
        Compute x(t-1) from xt using the model's predicted noise.

        Args:
            model_output : Predicted noise ε_θ(xt, t)  (B, C, H, W)
            t            : Current timestep             (B,)
            xt           : Noisy image at step t        (B, C, H, W)

        Returns:
            x_prev : Denoised image at step t-1
        """
        # Coefficients
        betas_t                = self._extract(self.betas, t, xt.shape)
        sqrt_one_minus_t       = self._extract(self.sqrt_one_minus_alpha_cumprod, t, xt.shape)
        sqrt_recip_alphas_t    = self._extract(self.sqrt_recip_alphas, t, xt.shape)

        # Predicted mean  μ_θ(xt, t) = (1/√αt) * (xt - βt/√(1-ᾱt) * ε_θ)
        model_mean = sqrt_recip_alphas_t * (
            xt - betas_t * model_output / sqrt_one_minus_t
        )

        # Add variance (no noise at the final step t=0)
        # Clamp to [-1,1] to prevent numerical blowup → RGB dot artifacts
        if (t == 0).all():
            return model_mean.clamp(-1, 1)

        posterior_variance_t = self._extract(self.posterior_variance, t, xt.shape)
        noise = torch.randn_like(xt)
        return (model_mean + torch.sqrt(posterior_variance_t) * noise).clamp(-1, 1)

    # ── Convenience: full reverse chain (used in inference) ───────────────
    @torch.no_grad()
    def sample(self, model, shape, save_every: int = 100, device="cpu"):
        """
        Generate images by running the full reverse diffusion chain.

        Args:
            model      : Trained U-Net noise predictor
            shape      : Output shape (B, C, H, W)
            save_every : Save a snapshot every N steps (for visualization)
            device     : torch device

        Returns:
            final_image : Generated image (B, C, H, W)
            snapshots   : List of (timestep, image) tuples for visualization
        """
        model.eval()
        x = torch.randn(shape, device=device)  # Start from pure noise
        snapshots = [(self.T, x.clone().cpu())]

        for t_val in reversed(range(self.T)):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            predicted_noise = model(x, t)
            x = self.reverse_step(predicted_noise, t, x)

            if t_val % save_every == 0 or t_val == 0:
                snapshots.append((t_val, x.clone().cpu()))

        return x, snapshots