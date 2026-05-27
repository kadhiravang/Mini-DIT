"""
dataset.py
----------
Unified dataset loader supporting both KITTI Raw and BDD100K.

BDD100K (recommended for DiT):
    Download: https://www.kaggle.com/datasets/marquis03/bdd100k
    Size: ~6GB (images only)
    Images: 100,000 driving scenes

    Expected structure:
        data/bdd100k/
        └── images/
            └── 100k/
                └── train/
                    ├── 0000f77c-6257be58.jpg
                    └── ... (70,000 training images)

KITTI Raw:
    Download: https://www.cvlibs.net/datasets/kitti/raw_data.php

Usage:
    loader = get_dataloader(root="data/bdd100k", dataset="bdd100k", image_size=64)
    loader = get_dataloader(root="data/kitti_raw", dataset="kitti", image_size=64)
"""

from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class BDD100KDataset(Dataset):
    def __init__(self, root, image_size=64, split="train"):
        self.root = Path(root)
        self.image_size = image_size
        # Try multiple folder structures automatically
        candidates = [
            self.root / split / "images",        # data/bdd100k/train/images
            self.root / "images" / "100k" / split, # data/bdd100k/images/100k/train
            self.root / split,                   # data/bdd100k/train
            self.root / "images" / split,        # data/bdd100k/images/train
        ]
        self.image_dir = None
        for c in candidates:
            if c.exists() and any(c.glob("*.jpg")) or any(c.glob("*.png")) if c.exists() else False:
                self.image_dir = c
                break
        if self.image_dir is None:
            for c in candidates:
                if c.exists():
                    self.image_dir = c
                    break
        if self.image_dir is None:
            raise FileNotFoundError(
                f"BDD100K images not found under {self.root}. "
                f"Tried: {[str(c) for c in candidates]}"
            )
        self.image_paths = sorted(
            list(self.image_dir.glob("*.jpg")) +
            list(self.image_dir.glob("*.png"))
        )
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {self.image_dir}")
        # Optional: subsample for faster training
        if hasattr(self, '_max_samples') and self._max_samples and len(self.image_paths) > self._max_samples:
            import random
            random.seed(42)
            self.image_paths = random.sample(self.image_paths, self._max_samples)
        print(f"[BDD100KDataset] Found {len(self.image_paths):,} images in {self.image_dir}")
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


class KITTIRawDataset(Dataset):
    def __init__(self, root, image_size=64):
        self.root = Path(root)
        self.image_size = image_size
        if not self.root.exists():
            raise FileNotFoundError(f"KITTI Raw directory not found: {self.root}")
        self.image_paths = sorted([
            p for p in self.root.rglob("*.png")
            if "image_02" in str(p) and "data" in str(p)
        ])
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {self.root}")
        print(f"[KITTIRawDataset] Found {len(self.image_paths):,} images across "
              f"{len(set(p.parent.parent.parent for p in self.image_paths))} sequences")
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


def get_dataloader(root, image_size=64, batch_size=16, num_workers=4,
                   dataset="kitti", split="train", max_samples=None):
    if dataset == "bdd100k":
        ds = BDD100KDataset(root=root, image_size=image_size, split=split)
    else:
        ds = KITTIRawDataset(root=root, image_size=image_size)
    # Subsample if requested
    if max_samples and len(ds) > max_samples:
        import random, torch
        random.seed(42)
        indices = random.sample(range(len(ds)), max_samples)
        ds = torch.utils.data.Subset(ds, indices)
        print(f"[Dataset] Subsampled to {max_samples:,} images")
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True, drop_last=True)


def denormalize(tensor):
    return (tensor * 0.5 + 0.5).clamp(0, 1)


if __name__ == "__main__":
    import sys
    dataset_type = sys.argv[1] if len(sys.argv) > 1 else "kitti"
    root = sys.argv[2] if len(sys.argv) > 2 else (
        "data/bdd100k" if dataset_type == "bdd100k" else "data/kitti_raw"
    )
    try:
        loader = get_dataloader(root=root, dataset=dataset_type,
                                image_size=64, batch_size=8, num_workers=0)
        batch = next(iter(loader))
        print(f"Batch shape : {batch.shape}")
        print(f"Dataset size: {len(loader.dataset):,} images")
        print(f"Value range : [{batch.min():.2f}, {batch.max():.2f}]")
        print(f"SUCCESS: {dataset_type} loaded!")
    except Exception as e:
        print(f"Error: {e}")