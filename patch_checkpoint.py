"""
patch_checkpoint.py
-------------------
One-time utility to inject patch_size into an existing checkpoint
that was saved before this metadata was tracked.

Run once:
    py patch_checkpoint.py --checkpoint checkpoints_dit_p2/ddpm_best.pt --patch_size 2
    py patch_checkpoint.py --checkpoint checkpoints_dit_p2/ddpm_latest.pt --patch_size 2
"""

import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--patch_size", type=int, required=True)
args = parser.parse_args()

ckpt = torch.load(args.checkpoint, map_location="cpu")
ckpt["args"]["patch_size"] = args.patch_size
torch.save(ckpt, args.checkpoint)
print(f"Patched {args.checkpoint} with patch_size={args.patch_size} ✅")
