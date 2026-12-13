"""Train one segmenter for the upgraded two-resolution study.

Differences from src/train.py, each motivated by the review:
  * standard protocol: 1,450 Kvasir-SEG + CVC-ClinicDB training pairs (PraNet split);
  * multi-resolution training: every batch is drawn at one side from --sides, so the
    high-resolution pass at inference is in-distribution instead of an extrapolation;
  * optional negative frames (empty masks) in training, so the network learns to stay silent;
  * mixed precision, fixed seeds, checkpoints and a JSON record of every setting.

Example (RTX 3050 Laptop, 4 GB):
  python upgrade/train.py --model pvtv2_b2_fpn --sides 224 288 352 --batch 8 --epochs 60 \
      --seed 7 --negatives data/Negatives/train --out runs/pvtb2_s7
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import Frames, MultiScaleBatches
from models import NAMES, build


def structure_loss(z, y):
    """Boundary-weighted BCE + weighted IoU (PraNet). Empty masks reduce to plain BCE."""
    w = 1 + 5 * torch.abs(F.avg_pool2d(y, 31, 1, 15) - y)
    bce = (w * F.binary_cross_entropy_with_logits(z, y, reduction='none')).sum((2, 3)) / w.sum((2, 3))
    p = torch.sigmoid(z)
    inter = (p * y * w).sum((2, 3))
    union = ((p + y) * w).sum((2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    has = (y.sum((2, 3)) > 0).float()
    return (bce + has * wiou).mean()


def augment(x, y, g):
    """Flips, mild colour jitter and random affine; image and mask share the grid."""
    if g.random() < .5:
        x, y = x.flip(3), y.flip(3)
    if g.random() < .5:
        x, y = x.flip(2), y.flip(2)
    n = len(x)
    ang = (torch.rand(n, device=x.device) - .5) * .7
    sc = .8 + .4 * torch.rand(n, device=x.device)
    c, s = ang.cos() / sc, ang.sin() / sc
    t = (torch.rand(2, n, device=x.device) - .5) * .2
    theta = torch.stack([c, -s, t[0], s, c, t[1]], 1).view(n, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)
    y = (F.grid_sample(y, grid, mode='nearest', padding_mode='reflection', align_corners=False) > .5).float()
    x = x * (1 + .2 * (torch.rand(n, 1, 1, 1, device=x.device) - .5)) + .1 * (torch.rand(n, 3, 1, 1, device=x.device) - .5)
    return x.clamp(-1, 1), y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=NAMES, required=True)
    p.add_argument('--train', default='data/TrainDataset')
    p.add_argument('--negatives', default=None, help='folder of polyp-free frames to mix into training')
    p.add_argument('--neg-fraction', type=float, default=.2, help='target share of negatives per epoch')
    p.add_argument('--sides', nargs='+', type=int, default=[224, 288, 352])
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--no-pretrained', action='store_true')
    p.add_argument('--out', required=True)
    p.add_argument('--max-steps', type=int, default=0, help='debug: stop after this many steps')
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)  # a crashed run restarts from scratch
    sources = [(Path(a.train) / 'images', Path(a.train) / 'masks')]
    if a.negatives:
        sources.append((Path(a.negatives), None))
    ds = Frames(sources, sides=a.sides)
    n_pos = ds.positives(); n_neg = len(ds) - n_pos
    # oversample or subsample negatives to the requested share by repeating indices
    if n_neg:
        want = int(round(a.neg_fraction / (1 - a.neg_fraction) * n_pos))
        neg_idx = [i for i, (_, q) in enumerate(ds.items) if q is None]
        rep = [neg_idx[k % n_neg] for k in range(want)]
        ds.items = [it for it in ds.items if it[1] is not None] + [ds.items[i] for i in rep]
    sampler = MultiScaleBatches(len(ds), a.batch, a.sides, a.seed)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, pin_memory=dev == 'cuda',
                        persistent_workers=a.workers > 0)
    net = build(a.model, pretrained=not a.no_pretrained).to(dev)
    enc = [p_ for k, p_ in net.named_parameters() if k.startswith(('encoder', 'net.backbone'))]
    rest = [p_ for k, p_ in net.named_parameters() if not k.startswith(('encoder', 'net.backbone'))]
    opt = torch.optim.AdamW([dict(params=enc, lr=a.lr), dict(params=rest, lr=a.lr * 10)], weight_decay=1e-4)
    steps = a.epochs * len(sampler)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 10], total_steps=steps, pct_start=.05)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == 'cuda')
    g = random.Random(a.seed)
    meta = dict(vars(a), positives=n_pos, negatives_available=n_neg, negatives_used=len(ds) - n_pos, device=dev,
                torch=torch.__version__, parameters=sum(p_.numel() for p_ in net.parameters()))
    (out / 'config.json').write_text(json.dumps(meta, indent=2))
    log = open(out / 'training.csv', 'w'); log.write('epoch,loss,seconds\n')
    start, step = time.time(), 0
    for epoch in range(1, a.epochs + 1):
        net.train(); total = 0.0; seen = 0
        for x, y, _, _ in loader:
            x, y = augment(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), g)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                loss = structure_loss(net(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(x); seen += len(x); step += 1
            if a.max_steps and step >= a.max_steps:
                break
        log.write(f'{epoch},{total / max(seen, 1):.5f},{time.time() - start:.1f}\n'); log.flush()
        print(epoch, round(total / max(seen, 1), 4), round(time.time() - start), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    torch.save(net.state_dict(), out / 'model.pt')
    print('saved', out / 'model.pt')


if __name__ == '__main__':
    main()
