"""Folder datasets for the standard polyp-segmentation protocol plus negative frames.

Expected layout (the widely used PraNet / Polyp-PVT split):
  data/TrainDataset/{images,masks}/                 1,450 pairs (900 Kvasir-SEG + 550 CVC-ClinicDB)
  data/TestDataset/<name>/{images,masks}/           Kvasir, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, CVC-300
  data/PolypGen/{images,masks}/                     official PolypGen release (positives and negatives)
  data/Negatives/train/*.jpg|png                    frames with no polyp, for training (optional)
  data/Negatives/calib/*.jpg|png                    frames with no polyp, held out for calibration

A missing mask file, or an all-zero mask, marks a negative frame.
"""
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')


def listing(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXT)


def find_mask(mask_dir, stem):
    if mask_dir is None:
        return None
    for ext in EXT:
        p = Path(mask_dir) / (stem + ext)
        if p.exists():
            return p
    for p in Path(mask_dir).glob(stem + '*'):   # PolypGen uses <stem>_mask.jpg
        if p.suffix.lower() in EXT:
            return p
    return None


def polypgen_group(stem):
    """Center code for still images (C1..C6) and sequence code for video frames."""
    m = re.search(r'(seq\d+)', stem, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r'(C\d)', stem)
    return m.group(1) if m else 'unknown'


def one_group(stem):
    """Module-level (picklable) default, so DataLoader workers also start on Windows."""
    return 'all'


class Frames(Dataset):
    """Returns float image in [-1, 1] (3xHxW), binary mask (1xHxW), id and group."""

    def __init__(self, sources, sides=(352,), group_fn=None):
        """sources: list of (image_dir, mask_dir_or_None); mask_dir None means all negatives."""
        self.items = [(p, find_mask(m, p.stem)) for img_dir, m in sources for p in listing(img_dir)]
        self.sides, self.group_fn = tuple(sides), group_fn or one_group

    def positives(self):
        return sum(q is not None for _, q in self.items)

    def __len__(self):
        return len(self.items)

    def load(self, i):
        p, q = self.items[i]
        img = Image.open(p).convert('RGB')
        if q is None:
            gt = Image.new('L', img.size, 0)
        else:
            gt = Image.open(q).convert('L')
            if gt.size != img.size:
                gt = gt.resize(img.size, Image.NEAREST)
        return img, gt

    def __getitem__(self, key):
        i, side = key if isinstance(key, tuple) else (key, self.sides[0])
        img, gt = self.load(i)
        img = img.resize((side, side), Image.BILINEAR)
        gt = gt.resize((side, side), Image.NEAREST)
        x = torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1).permute(2, 0, 1)
        y = torch.from_numpy((np.asarray(gt) >= 128).astype(np.float32))[None]
        p = self.items[i][0]
        return x, y, p.stem, self.group_fn(p.stem)


class MultiScaleBatches(torch.utils.data.Sampler):
    """Batch sampler that draws one training resolution per batch, so a single network
    is trained for every resolution the cascade will use at inference. It yields
    (index, side) pairs, which also works with DataLoader worker processes."""

    def __init__(self, n, batch, sides, seed):
        self.n, self.batch, self.sides, self.rng = n, batch, tuple(sides), random.Random(seed)

    def __iter__(self):
        order = list(range(self.n))
        self.rng.shuffle(order)
        for k in range(0, self.n - self.batch + 1, self.batch):
            side = self.rng.choice(self.sides)
            yield [(i, side) for i in order[k:k + self.batch]]

    def __len__(self):
        return self.n // self.batch
