"""Batch-one latency of single-pass and cascade policies on CPU or GPU.

Each pass includes resizing from a source-sized frame, the network, interpolation of the
logits to the evaluation grid and the support score, because a deployed cascade pays for
all of them. Cascade policies replay the retry pattern observed on a scored dataset.

Example (released MobileNetV2 model, laptop CPU with 4 threads):
  python upgrade/latency.py --release v3 --seed 7 --scores results/transfer/PolypGen_v3_7.csv \
      --threshold 5.362642 --device cpu --threads 4 --out runs/latency_cpu.csv
Example (upgraded model on GPU):
  python upgrade/latency.py --model pvtv2_b2_fpn --ckpt runs/pvtb2_s7/model.pt --sides 224 352 \
      --scores runs/scores/PolypGen_pvtb2_7.csv --threshold <t> --device cuda --out runs/latency_gpu.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load(a):
    if a.release:
        sys.path.insert(0, str(ROOT / 'src'))
        if a.release == 'v3':
            from model_v3 import RefinerV3
            net = RefinerV3(); net.load_state_dict(torch.load(ROOT / f'weights/v3_seed{a.seed}/complete.pt', map_location='cpu'))
        else:
            from lraspp_study import Control
            net = Control(); net.load_state_dict(torch.load(ROOT / f'weights/lraspp_seed{a.seed}/control.pt', map_location='cpu'))
        return net
    from models import build
    net = build(a.model, pretrained=False); net.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    return net


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', choices=['v3', 'lraspp'])
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--model'); p.add_argument('--ckpt')
    p.add_argument('--sides', nargs=2, type=int, default=[160, 256])
    p.add_argument('--grid', type=int, default=None)
    p.add_argument('--source', nargs=2, type=int, default=[576, 720], help='source frame height width')
    p.add_argument('--scores', required=True); p.add_argument('--threshold', type=float, required=True)
    p.add_argument('--gate', type=float, default=-2.0)
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--device', default='cpu'); p.add_argument('--threads', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device
    net = load(a).to(dev).eval()
    lo, hi = a.sides; grid = a.grid or lo
    src = (torch.rand(1, 3, *a.source, generator=torch.Generator().manual_seed(0)) * 2 - 1).to(dev)
    sync = (lambda: torch.cuda.synchronize()) if dev.startswith('cuda') else (lambda: None)

    def one(side):
        x = F.interpolate(src, size=(side, side), mode='bilinear', align_corners=False)
        z = net(x, base_only=True)
        z = F.interpolate(z, size=(grid, grid), mode='bilinear', align_corners=False)
        return float(z.flatten(1).topk(max(1, grid * grid // 100), 1).values.mean())   # host sync, as in deployment

    def clock(fn):
        sync(); t0 = time.perf_counter(); fn(); sync(); return (time.perf_counter() - t0) * 1e3

    d = pd.read_csv(a.scores)
    if 'id' in d:
        d = d[(d.truth > 0) | d.id.astype(str).str.startswith('negative_') | ~d.id.astype(str).str.startswith('positive')]
    lo_score = d.lo.values
    idx = np.random.default_rng(2026).choice(len(lo_score), min(a.frames, len(lo_score)), replace=False)
    plans = {'low': np.zeros(len(idx), bool), 'high': None,
             'full cascade': lo_score[idx] <= a.threshold,
             'gated cascade': (lo_score[idx] <= a.threshold) & (lo_score[idx] > a.gate)}
    for _ in range(10):
        one(lo); one(hi)
    rows = []
    for name, retry in plans.items():
        if retry is None:
            ts = np.array([clock(lambda: one(hi)) for _ in idx])
        else:
            ts = np.array([clock(lambda r=r: (one(lo), one(hi) if r else None)) for r in retry])
        rows.append(dict(policy=name, device=dev, threads=torch.get_num_threads(), retry=np.nan if retry is None else retry.mean(),
                         mean=ts.mean(), median=np.median(ts), p95=np.percentile(ts, 95)))
    out = pd.DataFrame(rows); print(out.round(2).to_string(index=False))
    out.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
