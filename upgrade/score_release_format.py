"""Score a RefinerV3 checkpoint on the released cohorts and write per-frame CSVs in the
schema of results/transfer (id, group, truth, lo, hi, pklo, pkhi, area1, area2, tp1, tp2).
Uses exactly the inference code of src/transfer.py (160 px grid, top-256 support).

  python upgrade/score_release_format.py --ckpt runs/ms_seed7/complete.pt --tag ms --seed 7 \
      --data data --out runs/scores_ms
`--data` holds recovery_eval.npz, CVC-*.npz and PolypGen.npz (or PolypGen_small.npz + PolypGen_big.npz).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from model_v3 import RefinerV3  # noqa: E402
from transfer import infer, macs  # noqa: E402

SETS = ('Cecum', 'CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'PolypGen')


def cohort(data, key):
    if key == 'Cecum':
        d = np.load(data / 'recovery_eval.npz')
        x, big = d['small'], d['large']
        return x, big, np.zeros((len(x), 160, 160), bool), np.where(d['cal'], 'cal', 'test'), np.arange(len(x))
    if key == 'PolypGen' and not (data / 'PolypGen.npz').exists():
        s, b = np.load(data / 'PolypGen_small.npz'), np.load(data / 'PolypGen_big.npz')
        assert (s['ids'] == b['ids']).all()
        return s['x'], b['big'], s['y'], s['groups'], s['ids']
    d = np.load(data / f'{key}.npz')
    return d['x'], d['big'], d['y'], d['groups'], d['ids']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True); p.add_argument('--tag', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=0)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = RefinerV3(); net.load_state_dict(torch.load(a.ckpt, map_location='cpu')); net = net.to(dev).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(side=s, mac=macs(net, s, dev)) for s in (160, 256)]).to_csv(a.out / f'{a.tag}_cost.csv', index=False)
    for key in SETS:
        x, big, y, groups, ids = cohort(a.data, key)
        lo, pklo, area1, tp1 = infer(net, x, y, dev)
        hi, pkhi, area2, tp2 = infer(net, big, y, dev)
        size = y.sum((1, 2))
        pd.DataFrame(dict(id=ids, group=groups, truth=size, lo=lo, hi=hi, pklo=pklo, pkhi=pkhi,
                          area1=area1.astype(int), area2=area2.astype(int), tp1=tp1.astype(int), tp2=tp2.astype(int))
                     ).to_csv(a.out / f'{key}_{a.tag}_{a.seed}.csv', index=False)
        print(key, len(ids), flush=True)


if __name__ == '__main__':
    main()
