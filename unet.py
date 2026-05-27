"""
unet.py
-------
U-Net architecture for DDPM noise prediction.

Architecture overview:
    Input: noisy image xt  +  timestep embedding t
    Output: predicted noise ε_θ(xt, t)

Structure:
    Encoder (downsampling) → Bottleneck → Decoder (upsampling)
    Skip connections between matching encoder/decoder layers.

Each block uses:
    - ResNet-style residual connections
    - Timestep embedding injected via AdaGN (adaptive group norm)
    - Self-attention at lower resolutions (bottleneck)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
# TIMESTEP EMBEDDING
# Sinusoidal positional encoding (same as Transformer), then projected via MLP
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim * 4),
        )

    def forward(self, t: torch.Tensor):
        """
        Args:
            t : (B,) integer timesteps

        Returns:
            emb : (B, dim*4) timestep embeddings
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        emb  = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        return self.mlp(emb)


# ══════════════════════════════════════════════════════════════════════════════
# RESIDUAL BLOCK
# Conv → GroupNorm → SiLU → inject timestep → Conv → residual add
# ══════════════════════════════════════════════════════════════════════════════

class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.1):
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        # Project time embedding to channel dimension
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.norm2   = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2   = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # 1x1 conv to match channels if needed
        self.residual_conv = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor):
        h = self.conv1(F.silu(self.norm1(x)))

        # Inject timestep embedding (broadcast over H, W)
        h = h + self.time_mlp(time_emb)[:, :, None, None]

        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.residual_conv(x)


# ══════════════════════════════════════════════════════════════════════════════
# SELF-ATTENTION BLOCK
# Used at bottleneck to capture global context
# ══════════════════════════════════════════════════════════════════════════════

class SelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm  = nn.GroupNorm(8, channels)
        self.attn  = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        h = self.norm(x)

        # Flatten spatial dims → sequence
        h = h.reshape(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)

        return x + h  # Residual


# ══════════════════════════════════════════════════════════════════════════════
# DOWNSAMPLING / UPSAMPLING
# ══════════════════════════════════════════════════════════════════════════════

class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# ══════════════════════════════════════════════════════════════════════════════
# FULL U-NET
# ══════════════════════════════════════════════════════════════════════════════

class UNet(nn.Module):
    def __init__(
        self,
        in_channels:    int   = 3,
        base_channels:  int   = 64,
        channel_mults:  tuple = (1, 2, 4, 8),
        num_res_blocks: int   = 2,
        time_emb_dim:   int   = 256,
        dropout:        float = 0.1,
    ):
        """
        Args:
            in_channels    : Image channels (3 for RGB)
            base_channels  : Channel width at first layer
            channel_mults  : Channel multipliers at each resolution level
            num_res_blocks : Residual blocks per resolution
            time_emb_dim   : Dimension of sinusoidal timestep embedding
            dropout        : Dropout rate
        """
        super().__init__()

        self.time_embedding = SinusoidalTimestepEmbedding(time_emb_dim)
        time_dim = time_emb_dim * 4

        channels = [base_channels * m for m in channel_mults]

        # ── Input projection ──────────────────────────────────────────────
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ── Encoder (downsampling path) ───────────────────────────────────
        self.encoder_blocks = nn.ModuleList()
        self.downsamples    = nn.ModuleList()

        in_ch = base_channels
        skip_channels = [in_ch]  # track channels for skip connections

        for i, out_ch in enumerate(channels):
            for _ in range(num_res_blocks):
                self.encoder_blocks.append(ResBlock(in_ch, out_ch, time_dim, dropout))
                in_ch = out_ch
                skip_channels.append(in_ch)

            if i < len(channels) - 1:  # No downsample at last level
                self.downsamples.append(Downsample(in_ch))
                skip_channels.append(in_ch)
            else:
                self.downsamples.append(nn.Identity())

        # ── Bottleneck ────────────────────────────────────────────────────
        self.bottleneck_res1 = ResBlock(in_ch, in_ch, time_dim, dropout)
        self.bottleneck_attn = SelfAttention(in_ch)
        self.bottleneck_res2 = ResBlock(in_ch, in_ch, time_dim, dropout)

        # ── Decoder (upsampling path) ─────────────────────────────────────
        self.decoder_blocks = nn.ModuleList()
        self.upsamples      = nn.ModuleList()

        for i, out_ch in enumerate(reversed(channels)):
            for j in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                self.decoder_blocks.append(
                    ResBlock(in_ch + skip_ch, out_ch, time_dim, dropout)
                )
                in_ch = out_ch

            if i < len(channels) - 1:
                self.upsamples.append(Upsample(in_ch))
            else:
                self.upsamples.append(nn.Identity())

        # ── Output projection ─────────────────────────────────────────────
        self.output_norm = nn.GroupNorm(8, in_ch)
        self.output_conv = nn.Conv2d(in_ch, in_channels, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        """
        Args:
            x : Noisy image (B, C, H, W)
            t : Timesteps   (B,)

        Returns:
            Predicted noise (B, C, H, W) — same shape as input
        """
        # Timestep embedding
        time_emb = self.time_embedding(t)

        # Input projection
        x = self.input_conv(x)

        # Encoder
        skips = [x]
        block_idx = 0
        down_idx  = 0

        n_levels    = len(self.downsamples)
        blocks_per  = len(self.encoder_blocks) // n_levels

        for level in range(n_levels):
            for _ in range(blocks_per):
                x = self.encoder_blocks[block_idx](x, time_emb)
                skips.append(x)
                block_idx += 1

            x = self.downsamples[down_idx](x)
            if not isinstance(self.downsamples[down_idx], nn.Identity):
                skips.append(x)
            down_idx += 1

        # Bottleneck
        x = self.bottleneck_res1(x, time_emb)
        x = self.bottleneck_attn(x)
        x = self.bottleneck_res2(x, time_emb)

        # Decoder
        block_idx = 0
        up_idx    = 0

        for level in range(n_levels):
            for _ in range(blocks_per + 1):
                skip = skips.pop()
                x = torch.cat([x, skip], dim=1)
                x = self.decoder_blocks[block_idx](x, time_emb)
                block_idx += 1

            x = self.upsamples[up_idx](x)
            up_idx += 1

        # Output
        x = self.output_conv(F.silu(self.output_norm(x)))
        return x


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    model = UNet(
        in_channels=3,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
    ).to(device)

    x = torch.randn(2, 3, 64, 64).to(device)
    t = torch.randint(0, 1000, (2,)).to(device)

    out = model(x, t)
    print(f"Input shape : {x.shape}")
    print(f"Output shape: {out.shape}")   # Should match input shape

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
