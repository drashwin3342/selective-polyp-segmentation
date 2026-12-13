"""One command for the Section 5.8 / Table 7 experiments on a CUDA GPU (written for an RTX 3050 Laptop, 4 GB).

It trains each model and seed with mixed-resolution batches on the standard Kvasir-SEG + CVC-ClinicDB split,
scores the 224/352 cascade on the five standard test sets and on PolypGen, runs the matched-alarm and
Learn-then-Test analysis, and writes `table7.json`. Send that file (and `runs_gpu/summary/*.csv`) back and the
manuscript can be filled automatically.

Folder layout expected (the PraNet/Polyp-PVT release; see upgrade/README.md):
  data/TrainDataset/{images,masks}
  data/TestDataset/{Kvasir,CVC-ClinicDB,CVC-ColonDB,ETIS-LaribPolypDB,CVC-300}/{images,masks}
  data/PolypGen/{images,masks}      positives and negatives; file names must contain the seqN / C1..C6 code
  data/Negatives/train/*.jpg         optional polyp-free frames for training (never PolypGen frames)

Usage (Windows PowerShell or any shell, from the repository root):
  pip install timm
  python upgrade/run_all_gpu.py --models pvtv2_b2_fpn pvtv2_b0_fpn --seeds 7 17 27
Rough time on an RTX 3050 Laptop (a guess, not measured): PVTv2-b2 1–2 h per seed (60 epochs, batch 4), PVTv2-b0 about 30 min per seed. If CUDA runs out of memory, add --batch 2.
Finished runs are skipped, so the script can be stopped and restarted.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'upgrade'
TESTS = ('Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300')
TAG = {'pvtv2_b2_fpn': 'pvtb2', 'pvtv2_b0_fpn': 'pvtb0', 'mnv2_fpn': 'mnv2fpn', 'lraspp_mnv3': 'lraspp2'}


def run(*args):
    print('>>', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def preflight(a, data):
    import torch
    try:
        import timm
        tv = timm.__version__
    except ImportError:
        sys.exit('timm is missing: pip install "timm==0.9.16"')
    cuda = torch.cuda.is_available()
    print(f'torch {torch.__version__}, timm {tv}, CUDA {cuda}' + (f' ({torch.cuda.get_device_name(0)})' if cuda else ''))
    if not cuda and not a.allow_cpu:
        sys.exit('No CUDA GPU visible to this Python. Activate the environment with the CUDA build of PyTorch.')
    need = [data / 'TrainDataset' / 'images', data / 'TrainDataset' / 'masks', data / 'PolypGen' / 'images']
    missing = [str(p) for p in need if not p.is_dir()]
    if missing:
        sys.exit('Missing data folders: ' + ', '.join(missing))
    absent = [t for t in TESTS if not (data / 'TestDataset' / t / 'images').is_dir()]
    if absent:
        print('WARNING: these test sets are missing and will be skipped:', ', '.join(absent))
    sys.path.insert(0, str(UP))
    from models import build
    for m in a.models:  # build each model once so a timm/torch mismatch fails here, not after an hour
        net = build(m, pretrained=False)
        with torch.no_grad():
            z = net(torch.zeros(1, 3, 224, 224))
        assert z.shape[-2:] == (224, 224), z.shape
    print('preflight ok')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', default=['pvtv2_b2_fpn', 'pvtv2_b0_fpn'])
    p.add_argument('--seeds', nargs='+', type=int, default=[7, 17, 27])
    p.add_argument('--data', default='data')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=0, help='0 = 4 for PVTv2-b2 (fits 4 GB), 8 otherwise')
    p.add_argument('--sides', nargs=2, type=int, default=[224, 352], help='low and high inference sides')
    p.add_argument('--out', default='runs_gpu')
    p.add_argument('--workers', type=int, default=2, help='DataLoader workers (0 if Windows reports worker errors)')
    p.add_argument('--allow-cpu', action='store_true', help='testing only: run without a GPU')
    p.add_argument('--no-pretrained', action='store_true', help='testing only')
    p.add_argument('--max-steps', type=int, default=0, help='testing only')
    a = p.parse_args()
    data, out = Path(a.data), Path(a.out)
    preflight(a, data)
    scores = out / 'scores'
    neg = data / 'Negatives' / 'train'
    for model in a.models:
        tag = TAG[model]
        for seed in a.seeds:
            ckpt = out / f'{tag}_s{seed}' / 'model.pt'
            if not ckpt.exists():
                extra = ['--negatives', neg] if neg.exists() else []
                extra += ['--no-pretrained'] if a.no_pretrained else []
                extra += ['--max-steps', a.max_steps] if a.max_steps else []
                extra += ['--workers', 0 if a.max_steps else a.workers]
                run(UP / 'train.py', '--model', model, '--train', data / 'TrainDataset', '--sides', 224, 288, 352,
                    '--batch', a.batch or (4 if model == 'pvtv2_b2_fpn' else 8), '--epochs', a.epochs, '--seed', seed, '--out', ckpt.parent, *extra)
            for name in TESTS + ('PolypGen',):
                folder = data / ('PolypGen' if name == 'PolypGen' else f'TestDataset/{name}')
                if (scores / f'{name}_{tag}_{seed}.csv').exists() or not folder.exists():
                    continue
                run(UP / 'scores.py', '--ckpt', ckpt, '--model', model, '--sides', *a.sides,
                    '--images', folder / 'images', '--masks', folder / 'masks', '--dataset', name,
                    '--tag', tag, '--seed', seed, '--out', scores)
        an = out / 'summary' / tag
        if not an.exists() and (scores / f'PolypGen_{tag}_{a.seeds[0]}.csv').exists():
            run(UP / 'analysis.py', '--scores', scores, '--dataset', 'PolypGen', '--models', tag,
                '--seeds', *a.seeds, '--out', an)

    # Table 7: native-resolution Dice of each single pass on the positive test sets, PolypGen matched-alarm Dice
    rows = []
    for model in a.models:
        tag = TAG[model]
        row = dict(model=model)
        for name in TESTS:
            fs = [scores / f'{name}_{tag}_{s}.csv' for s in a.seeds]
            if all(f.exists() for f in fs):
                row[name + '_high'] = float(np.mean([pd.read_csv(f).dice2_native.mean() for f in fs]))
                row[name + '_low'] = float(np.mean([pd.read_csv(f).dice1_native.mean() for f in fs]))
        m = out / 'summary' / tag / 'matched_alarm.csv'
        if m.exists():
            t = pd.read_csv(m)
            t5 = t[t.target == 0.05].set_index('policy')
            for pol in t5.index:
                row[f'polypgen_dice5_{pol}'] = float(t5.loc[pol, 'dice'])
                row[f'mmac5_{pol}'] = float(t5.loc[pol, 'mac'])
        ci = out / 'summary' / tag / 'matched_alarm_ci.csv'
        if ci.exists():
            c = pd.read_csv(ci)
            for _, r in c[c.target == 0.05].iterrows():
                row[f'ci5_{r.policy}'] = [float(r.delta), float(r.lo), float(r.hi)]
        ltt = out / 'summary' / tag / 'ltt_summary.csv'
        if ltt.exists():
            row['ltt'] = pd.read_csv(ltt).to_dict(orient='records')
        rows.append(row)
    Path('table7.json').write_text(json.dumps(dict(seeds=a.seeds, sides=a.sides, rows=rows), indent=1))
    print('wrote table7.json')


if __name__ == '__main__':
    main()
