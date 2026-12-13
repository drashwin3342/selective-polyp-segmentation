"""Write per-frame scores for two input resolutions in the release CSV schema.

Columns: id, group, truth, lo, hi, pklo, pkhi, area1, area2, tp1, tp2  (evaluation grid = --grid)
plus native-resolution Dice of each pass (dice1_native, dice2_native) and mask areas there.

Example:
  python upgrade/scores.py --ckpt runs/pvtb2_s7/model.pt --model pvtv2_b2_fpn --sides 224 352 \
      --images data/PolypGen/images --masks data/PolypGen/masks --dataset PolypGen --tag pvtb2 --seed 7 \
      --out runs/scores
Then: python upgrade/analysis.py --scores runs/scores --dataset PolypGen --models pvtb2 --seeds 7 17 27 --out ...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from data import EXT, find_mask, listing, polypgen_group
from models import NAMES, build


def support(z, k):
    return z.flatten(1).topk(k, 1).values.mean(1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--model', choices=NAMES, required=True)
    p.add_argument('--sides', nargs=2, type=int, default=[224, 352])
    p.add_argument('--grid', type=int, default=None, help='evaluation grid (default: the low side)')
    p.add_argument('--topk-frac', type=float, default=.01, help='support = mean of the top fraction of grid logits')
    p.add_argument('--images', required=True)
    p.add_argument('--masks', default=None, help='omit for an all-negative folder')
    p.add_argument('--negative', action='store_true', help='treat every frame as negative')
    p.add_argument('--dataset', required=True)
    p.add_argument('--tag', required=True, help='model label used in output file names')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = build(a.model, pretrained=False)
    net.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    net = net.to(dev).eval()
    lo_side, hi_side = a.sides
    grid = a.grid or lo_side
    k = max(1, int(round(a.topk_frac * grid * grid)))
    rows = []
    for path in listing(a.images):
        img = Image.open(path).convert('RGB')
        q = None if a.negative else find_mask(a.masks, path.stem)
        gt = np.zeros(img.size[::-1], bool) if q is None else np.asarray(Image.open(q).convert('L').resize(img.size, Image.NEAREST)) >= 128
        g_t = torch.from_numpy(np.asarray(Image.fromarray(gt.astype(np.uint8) * 255).resize((grid, grid), Image.NEAREST)) >= 128).to(dev)
        g_n = torch.from_numpy(gt).to(dev)
        row = dict(id=path.stem, group=polypgen_group(path.stem) if a.dataset == 'PolypGen' else a.dataset, truth=int(g_t.sum()))
        for j, side in ((1, lo_side), (2, hi_side)):
            x = torch.from_numpy(np.asarray(img.resize((side, side), Image.BILINEAR), np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(dev)
            z = net(x).float()
            zg = F.interpolate(z, size=(grid, grid), mode='bilinear', align_corners=False)
            zn = F.interpolate(z, size=gt.shape, mode='bilinear', align_corners=False)[0, 0] > 0
            m = zg[0, 0] > 0
            row['lo' if j == 1 else 'hi'] = float(support(zg, k)[0])
            row['pklo' if j == 1 else 'pkhi'] = float(F.avg_pool2d(zg.sigmoid(), 3, 1).amax())
            row[f'area{j}'] = int(m.sum()); row[f'tp{j}'] = int((m & g_t).sum())
            inter = int((zn & g_n).sum()); s = int(zn.sum()) + int(g_n.sum())
            row[f'dice{j}_native'] = 2 * inter / s if s else 1.0
            row[f'area{j}_native'] = int(zn.sum())
        rows.append(row)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f'{a.dataset}_{a.tag}_{a.seed}.csv', index=False)
    # arithmetic cost of each pass, convolution multiply-accumulates
    totals = []
    hooks = [m.register_forward_hook(lambda mod, i, o: totals.append(o.numel() * mod.weight[0].numel()))
             for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    cost = []
    for side in (lo_side, hi_side):
        totals.clear(); net(torch.zeros(1, 3, side, side, device=dev)); cost.append(dict(side=side, mac=sum(totals)))
    for h in hooks:
        h.remove()
    pd.DataFrame(cost).to_csv(out / f'{a.tag}_cost.csv', index=False)
    print('wrote', len(rows), 'frames to', out)


if __name__ == '__main__':
    main()
