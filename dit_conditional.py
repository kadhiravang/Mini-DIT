"""
dit_conditional.py
------------------
Class-conditional DiT — extends dit.py with label conditioning.

The only change from the unconditional DiT is:
  - A label embedding (nn.Embedding) projects class label → hidden_size*4
  - Label embedding is ADDED to timestep embedding before AdaLN-Zero
  - This is exactly how the DiT paper conditions on ImageNet class labels

This proves the architecture is correct — MNIST gives clear results
in ~50 epochs because:
  1. Class conditioning tells the model what to generate
  2. 49 tokens (28×28, patch=4) is manageable
  3. Simple digit structure is learnable from 60K images

Usage:
    # Train class-conditional on MNIST
    python train_mnist.py

    # Generate digits
    python inference_compare.py --mnist_checkpoint checkpoints_mnist/dit_mnist_best.pt
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Timestep embedding (identical to dit.py) ──────────────────────────────────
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


# ── Class label embedding ──────────────────────────────────────────────────────
class LabelEmbedding(nn.Module):
    """
    Projects integer class label → hidden_size*4 embedding.

    Uses num_classes+1 entries where index num_classes = "null class"
    for classifier-free guidance dropout during training.

    At inference time, pass the real label for conditioned generation.
    """
    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float = 0.1):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.num_classes  = num_classes
        # +1 for the null (unconditional) class used during CFG training
        self.embedding = nn.Embedding(num_classes + 1, hidden_size * 4)

    def forward(self, labels: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Args:
            labels   : (B,) integer class labels in [0, num_classes-1]
            training : if True, randomly drop labels to null class (CFG training)

        Returns:
            emb : (B, hidden_size*4) label embeddings
        """
        if training and self.dropout_prob > 0:
            # Randomly replace some labels with null class index
            drop_mask = torch.rand(labels.shape, device=labels.device) < self.dropout_prob
            labels    = labels.clone()
            labels[drop_mask] = self.num_classes  # null class
        return self.embedding(labels)


# ── Patch embedding (identical to dit.py) ─────────────────────────────────────
class PatchEmbed(nn.Module):
    def __init__(self, img_size=28, patch_size=4, in_channels=1, hidden_size=256):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.patch_size  = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, hidden_size,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, hidden)


# ── AdaLN-Zero (identical to dit.py) ──────────────────────────────────────────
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


# ── DiT block (identical to dit.py) ───────────────────────────────────────────
class DiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, cond_dim: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.adaLN = AdaLNZero(hidden_size, cond_dim)
        self.attn  = nn.MultiheadAttention(hidden_size, num_heads,
                                           dropout=dropout, batch_first=True)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.ffn = nn.Sequential(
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
        attn_out, _ = self.attn(xn, xn, xn)
        x = x + g1.unsqueeze(1) * attn_out
        xn = self.adaLN.modulate(x, s2, sh2)
        x  = x + g2.unsqueeze(1) * self.ffn(xn)
        return x


# ── Final layer (identical to dit.py) ─────────────────────────────────────────
class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int,
                 out_channels: int, cond_dim: int):
        super().__init__()
        self.norm   = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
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


# ── Full conditional DiT ───────────────────────────────────────────────────────
class ConditionalDiT(nn.Module):
    """
    Class-conditional DiT.

    Conditioning signal = timestep_emb + label_emb
    Both are projected to hidden_size*4 and summed before AdaLN-Zero.

    Args:
        img_size      : Input image spatial size
        patch_size    : Patch size for tokenization
        in_channels   : Image channels (1 for MNIST grayscale, 3 for RGB)
        hidden_size   : Transformer hidden dimension
        depth         : Number of DiT blocks
        num_heads     : Attention heads
        num_classes   : Number of class labels (10 for MNIST digits)
        dropout       : Dropout rate
        label_dropout : Probability of dropping label → null class (for CFG training)
    """
    def __init__(
        self,
        img_size:      int   = 28,
        patch_size:    int   = 4,
        in_channels:   int   = 1,
        hidden_size:   int   = 256,
        depth:         int   = 6,
        num_heads:     int   = 4,
        num_classes:   int   = 10,
        mlp_ratio:     float = 4.0,
        dropout:       float = 0.0,
        label_dropout: float = 0.1,
    ):
        super().__init__()
        self.img_size    = img_size
        self.patch_size  = patch_size
        self.in_channels = in_channels
        self.num_patches = (img_size // patch_size) ** 2
        self.num_classes = num_classes

        # Conditioning dimension = hidden_size * 4
        cond_dim = hidden_size * 4

        # Timestep embedding
        self.t_embedder = TimestepEmbedding(hidden_size)

        # Class label embedding — the key addition vs unconditional DiT
        self.label_embedder = LabelEmbedding(num_classes, hidden_size, label_dropout)

        # Patch embedding + learnable positional encoding
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden_size)
        self.pos_embed   = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # DiT blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, cond_dim, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        # Final projection back to pixel space
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels, cond_dim)

        total = sum(p.numel() for p in self.parameters())
        print(f"[ConditionalDiT] img={img_size} patch={patch_size} "
              f"tokens={self.num_patches} classes={num_classes} "
              f"hidden={hidden_size} depth={depth} heads={num_heads} "
              f"params={total:,}")

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        p  = self.patch_size
        c  = self.in_channels
        h  = w = int(self.num_patches ** 0.5)
        x  = x.reshape(-1, h, w, p, p, c)
        x  = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(-1, c, h * p, w * p)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                labels: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Args:
            x       : Noisy image (B, C, H, W)
            t       : Timesteps   (B,)
            labels  : Class labels (B,) integer in [0, num_classes-1]
            training: Whether to apply label dropout (CFG training)

        Returns:
            Predicted noise (B, C, H, W)
        """
        # Conditioning = timestep embedding + class label embedding
        t_emb   = self.t_embedder(t)                          # (B, hidden*4)
        l_emb   = self.label_embedder(labels, training)       # (B, hidden*4)
        cond    = t_emb + l_emb                               # (B, hidden*4)

        # Patchify + positional encoding
        x = self.patch_embed(x) + self.pos_embed              # (B, N, hidden)

        # Run DiT blocks
        for block in self.blocks:
            x = block(x, cond)

        # Project back to patches → image
        x = self.final_layer(x, cond)                         # (B, N, p*p*C)
        x = self.unpatchify(x)                                # (B, C, H, W)
        return x


# ── MNIST-sized preset ────────────────────────────────────────────────────────
def DiT_MNIST(**kwargs):
    return ConditionalDiT(
        img_size    = 28,
        patch_size  = 2,       # 2 instead of 4 → smoother, 196 tokens
        in_channels = 1,
        hidden_size = 384,     # 256 → 384, bigger model
        depth       = 8,       # 6 → 8, more capacity
        num_heads   = 6,       # 4 → 6
        num_classes = 10,
        dropout     = 0.0,
        **kwargs,
    )


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = DiT_MNIST().to(device)

    x      = torch.randn(4, 1, 28, 28).to(device)
    t      = torch.randint(0, 1000, (4,)).to(device)
    labels = torch.randint(0, 10, (4,)).to(device)

    out = model(x, t, labels)
    print(f"Input : {x.shape}")
    print(f"Output: {out.shape}")   # should be (4, 1, 28, 28)
    assert out.shape == x.shape, "Shape mismatch!"
    print("ConditionalDiT sanity check passed!")
