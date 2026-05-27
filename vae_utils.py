"""
vae_utils.py
------------
Load the Stable Diffusion VAE and provide encode/decode helpers.

We use stabilityai/sd-vae-ft-mse — the exact VAE from the DiT paper.
It is frozen throughout training — we NEVER update its weights.

Scaling factor 0.18215:
    VAE outputs have high variance by default. The DiT paper scales
    latents by 0.18215 before diffusion and divides by 0.18215 before
    decoding. This brings the latent distribution closer to N(0,1),
    which is what the DDPM noise scheduler expects.

    Source: Rombach et al., LDM paper — this is the standard SD VAE scale.

Usage:
    vae = load_vae(device)
    latents = encode(vae, images)   # (B,3,H,W) → (B,4,H/8,W/8)
    images  = decode(vae, latents)  # (B,4,H/8,W/8) → (B,3,H,W)
"""

import torch

VAE_SCALE = 0.18215


def load_vae(device, dtype=torch.float32):
    """
    Load the Stable Diffusion VAE (stabilityai/sd-vae-ft-mse).

    This is the same VAE used in the DiT paper.
    Downloads automatically from HuggingFace on first run (~330MB).

    Args:
        device : torch device
        dtype  : model dtype (float32 recommended for stability)

    Returns:
        vae : Frozen AutoencoderKL model
    """
    try:
        from diffusers import AutoencoderKL
    except ImportError:
        raise ImportError(
            "diffusers not installed. Run: pip install diffusers transformers")

    print("Loading VAE (stabilityai/sd-vae-ft-mse)...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=dtype,
    ).to(device)

    # Freeze all VAE parameters — never updated during training
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False

    print("VAE loaded and frozen on", device)
    return vae


@torch.no_grad()
def encode(vae, images: torch.Tensor) -> torch.Tensor:
    """
    Encode images to latents using the frozen VAE.

    Uses the reparameterization trick: sample from the posterior
    distribution q(z|x) ~ N(mu, sigma). This adds a small amount
    of stochasticity — re-encoding the same image gives slightly
    different latents each time, which acts as a form of data augmentation.

    Args:
        vae    : Frozen AutoencoderKL
        images : (B, 3, H, W) images in [-1, 1]

    Returns:
        latents : (B, 4, H/8, W/8) scaled latents
    """
    # Encode to posterior distribution
    posterior = vae.encode(images).latent_dist

    # Sample from posterior (reparameterization trick)
    latents = posterior.sample()

    # Scale latents — brings distribution closer to N(0,1)
    # This is the standard DiT/LDM scaling factor
    latents = latents * VAE_SCALE

    return latents


@torch.no_grad()
def decode(vae, latents: torch.Tensor) -> torch.Tensor:
    """
    Decode latents back to images using the frozen VAE.

    Args:
        vae     : Frozen AutoencoderKL
        latents : (B, 4, H/8, W/8) scaled latents

    Returns:
        images : (B, 3, H, W) images in [-1, 1]
    """
    # Unscale latents before decoding
    latents = latents / VAE_SCALE

    # Decode to pixel space
    images = vae.decode(latents).sample

    return images


if __name__ == "__main__":
    import torch
    from torchvision import transforms
    from PIL import Image
    import numpy as np

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing vae_utils on: {device}\n")

    vae = load_vae(device)

    # Test with a random image
    dummy = torch.randn(2, 3, 128, 128).to(device)
    dummy = dummy.clamp(-1, 1)

    latents = encode(vae, dummy)
    print(f"Input  : {dummy.shape}   range [{dummy.min():.2f}, {dummy.max():.2f}]")
    print(f"Latents: {latents.shape}  range [{latents.min():.2f}, {latents.max():.2f}]")

    recon = decode(vae, latents)
    print(f"Recon  : {recon.shape}   range [{recon.min():.2f}, {recon.max():.2f}]")

    # Verify shapes
    assert latents.shape == (2, 4, 16, 16), f"Expected (2,4,16,16), got {latents.shape}"
    assert recon.shape   == (2, 3, 128, 128), f"Expected (2,3,128,128), got {recon.shape}"
    print("\nvae_utils sanity check passed!")
