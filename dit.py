"""
dit.py
------
Diffusion Transformer (DiT) — paper-exact implementation.
Peebles & Xie, ICCV 2023 | arXiv:2212.09748

Changes from previous version:
  [PAPER FIX] Fixed 2D sinusoidal positional embeddings
              (was learnable nn.Parameter, paper uses fixed sinusoidal)
              Reference: Section 3.1 of the paper, follows ViT-style 2D sin-cos

All other components unchanged:
  - AdaLN-Zero conditioning
  - DiT blocks (attention + FFN)
  - Final layer with zero-init
  - Unpatchify
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
# FIXED 2D SINUSOIDAL POSITIONAL EMBEDDING  (paper-exact)
# ══════════════════════════════════════════════════════════════════════════════

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """
    Generate fixed 2D sinusoidal positional embeddings.

    Following the DiT paper and ViT — positions are encoded using
    sin/cos functions at different frequencies, separately for
    height and width dimensions, then concatenated.

    Args:
        embed_dim : Total embedding dimension (split equally for H and W)
        grid_size : Number of patches per side (e.g. 8 for 8×8 latent)

    Returns:
        pos_embed : (grid_size*grid_size, embed_dim) numpy array
    """
    assert embed_dim % 2 == 0, "embed_dim must be even for 2D sin-cos pos embed"

    # Create grid of (x, y) positions
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid   = np.meshgrid(grid_w, grid_h)  # (2, grid_size, grid_size)
    grid   = np.stack(grid, axis=0)       # (2, grid_size, grid_size)
    grid   = grid.reshape([2, 1, grid_size, grid_size])

    # Encode each axis with half the dimensions
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])

    # Concatenate H and W embeddings
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)  # (N, embed_dim)
    return pos_embed


def _get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    1D sin-cos embedding for a grid of positions.
    Follows the original ViT implementation.
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega  = 1.0 / (10000 ** omega)  # (D/2,)

    pos = pos.reshape(-1)            # (N,)
    out = np.einsum('m,d->md', pos, omega)  # (N, D/2) outer product

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# TIMESTEP EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════

class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size * 4),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.hidden_size // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        emb  = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


# ══════════════════════════════════════════════════════════════════════════════
# LABEL EMBEDDING  (class conditioning)
# ══════════════════════════════════════════════════════════════════════════════

class LabelEmbedding(nn.Module):
    """
    Embeds class labels into vectors of size hidden_size*4.
    index num_classes = null class for CFG training.
    """
    def __init__(self, num_classes: int, hidden_size: int,
                 dropout_prob: float = 0.1):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.num_classes  = num_classes
        self.embedding    = nn.Embedding(num_classes + 1, hidden_size * 4)

    def forward(self, labels: torch.Tensor,
                training: bool = True) -> torch.Tensor:
        if training and self.dropout_prob > 0:
            drop_mask = torch.rand(labels.shape,
                                   device=labels.device) < self.dropout_prob
            labels = labels.clone()
            labels[drop_mask] = self.num_classes
        return self.embedding(labels)


# ══════════════════════════════════════════════════════════════════════════════
# PATCH EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════

class PatchEmbed(nn.Module):
    def __init__(self, img_size=8, patch_size=2, in_channels=4,
                 hidden_size=384):
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size  = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, hidden_size,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


# ══════════════════════════════════════════════════════════════════════════════
# AdaLN-ZERO
# ══════════════════════════════════════════════════════════════════════════════

class AdaLNZero(nn.Module):
    def __init__(self, hidden_size: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_size, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, cond):
        return self.adaLN_modulation(cond).chunk(6, dim=-1)

    def modulate(self, x, scale, shift):
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# ══════════════════════════════════════════════════════════════════════════════
# DiT BLOCK
# ══════════════════════════════════════════════════════════════════════════════

class DiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, cond_dim: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.adaLN = AdaLNZero(hidden_size, cond_dim)
        self.attn  = nn.MultiheadAttention(hidden_size, num_heads,
                                           dropout=dropout, batch_first=True)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.ffn   = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
        )
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, x, cond):
        s1, sh1, g1, s2, sh2, g2 = self.adaLN(x, cond)
        xn = self.adaLN.modulate(x, s1, sh1)
        ao, _ = self.attn(xn, xn, xn)
        x  = x + g1.unsqueeze(1) * ao
        xn = self.adaLN.modulate(x, s2, sh2)
        x  = x + g2.unsqueeze(1) * self.ffn(xn)
        return x


# ══════════════════════════════════════════════════════════════════════════════
# FINAL LAYER
# ══════════════════════════════════════════════════════════════════════════════

class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int,
                 out_channels: int, cond_dim: int):
        super().__init__()
        self.norm   = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size,
                                patch_size * patch_size * out_channels)
        self.adaLN_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * hidden_size),
        )
        nn.init.zeros_(self.adaLN_mod[-1].weight)
        nn.init.zeros_(self.adaLN_mod[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, cond):
        scale, shift = self.adaLN_mod(cond).chunk(2, dim=-1)
        x = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)


# ══════════════════════════════════════════════════════════════════════════════
# FULL DiT MODEL  (paper-exact with fixed sinusoidal pos embed)
# ══════════════════════════════════════════════════════════════════════════════

class DiT(nn.Module):
    """
    Paper-exact DiT with:
      - Fixed 2D sinusoidal positional embeddings (not learnable)
      - AdaLN-Zero conditioning (timestep + optional class label)
      - Zero-initialized output projections
    """
    def __init__(
        self,
        img_size:      int   = 16,
        patch_size:    int   = 2,
        in_channels:   int   = 4,
        hidden_size:   int   = 384,
        depth:         int   = 12,
        num_heads:     int   = 6,
        num_classes:   int   = 0,      # 0 = unconditional
        mlp_ratio:     float = 4.0,
        dropout:       float = 0.0,
        label_dropout: float = 0.1,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size    = img_size
        self.patch_size  = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_patches = (img_size // patch_size) ** 2

        cond_dim = hidden_size * 4

        # Timestep embedding
        self.t_embedder = TimestepEmbedding(hidden_size)

        # Class label embedding (optional)
        self.label_embedder = None
        if num_classes > 0:
            self.label_embedder = LabelEmbedding(
                num_classes, hidden_size, label_dropout)

        # Patch embedding
        self.patch_embed = PatchEmbed(img_size, patch_size,
                                      in_channels, hidden_size)

        # [PAPER FIX] Fixed 2D sinusoidal positional embedding
        # register_buffer = not a parameter, not updated during training
        grid_size = img_size // patch_size
        pos_embed = get_2d_sincos_pos_embed(hidden_size, grid_size)
        self.register_buffer(
            'pos_embed',
            torch.from_numpy(pos_embed).float().unsqueeze(0)
        )  # (1, num_patches, hidden_size)

        # DiT blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, cond_dim, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size,
                                      in_channels, cond_dim)

        total = sum(p.numel() for p in self.parameters())
        print(f"[DiT] img={img_size} patch={patch_size} "
              f"tokens={self.num_patches} in_ch={in_channels} "
              f"hidden={hidden_size} depth={depth} heads={num_heads} "
              f"classes={num_classes} pos_embed=fixed_sinusoidal "
              f"params={total:,}")

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        p  = self.patch_size
        c  = self.in_channels
        h  = w = int(self.num_patches ** 0.5)
        x  = x.reshape(-1, h, w, p, p, c)
        x  = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(-1, c, h * p, w * p)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                labels: torch.Tensor = None,
                training: bool = True) -> torch.Tensor:
        """
        Args:
            x       : Noisy latent (B, C, H, W)
            t       : Timesteps    (B,)
            labels  : Class labels (B,) — required if num_classes > 0
            training: Whether to apply label dropout

        Returns:
            Predicted noise (B, C, H, W)
        """
        # Conditioning = timestep + optional label embedding
        cond = self.t_embedder(t)
        if self.label_embedder is not None and labels is not None:
            cond = cond + self.label_embedder(labels, training)

        # Patchify + fixed sinusoidal positional embedding
        x = self.patch_embed(x) + self.pos_embed

        # DiT blocks
        for block in self.blocks:
            x = block(x, cond)

        # Final layer → unpatchify
        x = self.final_layer(x, cond)
        return self.unpatchify(x)


# ══════════════════════════════════════════════════════════════════════════════
# PRESET CONFIGS
# ══════════════════════════════════════════════════════════════════════════════

def DiT_S(img_size, patch_size=2, **kwargs):
    """DiT-Small — paper-exact config. depth=12, hidden=384, heads=6."""
    return DiT(img_size=img_size, patch_size=patch_size,
               hidden_size=384, depth=12, num_heads=6, **kwargs)

def DiT_B(img_size, patch_size=2, **kwargs):
    """DiT-Base. depth=12, hidden=768, heads=12."""
    return DiT(img_size=img_size, patch_size=patch_size,
               hidden_size=768, depth=12, num_heads=12, **kwargs)

def DiT_L(img_size, patch_size=4, **kwargs):
    """DiT-Large. depth=24, hidden=1024, heads=16."""
    return DiT(img_size=img_size, patch_size=patch_size,
               hidden_size=1024, depth=24, num_heads=16, **kwargs)

def DiT_XL(img_size, patch_size=2, **kwargs):
    """DiT-XL — full paper model. depth=28, hidden=1152, heads=16."""
    return DiT(img_size=img_size, patch_size=patch_size,
               hidden_size=1152, depth=28, num_heads=16, **kwargs)


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nRunning DiT sanity checks on: {device}\n")

    # Unconditional (BDD100K style)
    print("── Unconditional DiT-S (8×8 latent, 64 tokens) ──")
    m = DiT_S(img_size=8, patch_size=1, in_channels=4).to(device)
    x = torch.randn(2, 4, 8, 8, device=device)
    t = torch.randint(0, 1000, (2,), device=device)
    o = m(x, t)
    assert o.shape == x.shape
    print(f"  {x.shape} → {o.shape} ✅\n")

    # Class-conditional (CIFAR-10 style — paper exact)
    print("── Class-conditional DiT-S/2 (16×16 latent, 64 tokens) ──")
    m2 = DiT_S(img_size=16, patch_size=2, in_channels=4,
               num_classes=10).to(device)
    x2 = torch.randn(2, 4, 16, 16, device=device)
    lb = torch.randint(0, 10, (2,), device=device)
    o2 = m2(x2, t, lb)
    assert o2.shape == x2.shape
    print(f"  {x2.shape} → {o2.shape} ✅")
    print(f"  pos_embed shape: {m2.pos_embed.shape}  (fixed, not trained)")
    print(f"  pos_embed requires_grad: {m2.pos_embed.requires_grad}  ← False = paper-exact\n")
