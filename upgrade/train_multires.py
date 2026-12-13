"""Retrain the released MobileNetV2 segmenter (RefinerV3) with mixed-resolution batches.

Identical to `src/train.py --variant v3` (same 584-image Kvasir-SEG split, ImageNet
initialization, loss, augmentation, optimizer, 30 epochs, batch 16, seed handling) except
that each batch is drawn at 160 px or 256 px with equal probability, both resized directly
from the source image. With --sides 160 it reproduces the single-resolution recipe.
The decision heads are not fitted: only the base mask path is used by the two-scale policy.

  python upgrade/train_multires.py --data kvasir_train_ms.npz --init mobilenet_v2-7ebf99e0.pth \
      --sides 160 256 --seed 7 --out runs/ms_seed7
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from model_v3 import RefinerV3, augment, loss_v3  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, help='npz with x160,y160,x256,y256 for the training split')
    p.add_argument('--init', required=True, help='official torchvision MobileNetV2 ImageNet checkpoint')
    p.add_argument('--sides', nargs='+', type=int, default=[160, 256])
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = np.load(a.data)
    data = {s: (torch.from_numpy(d[f'x{s}']).permute(0, 3, 1, 2).float().div_(127.5).sub_(1),
                torch.from_numpy(d[f'y{s}'])[:, None].float()) for s in a.sides}
    n = len(next(iter(data.values()))[0])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    net = RefinerV3(); net.initialize(Path(a.init)); net = net.to(dev)
    heads = [q for k, q in net.named_parameters() if not k.startswith('encoder.')]
    opt = torch.optim.AdamW([dict(params=net.encoder.parameters(), lr=.0002), dict(params=heads, lr=.002)], weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=.00001)
    (out / 'config.json').write_text(json.dumps(dict(vars(a), n=n, device=dev, torch=torch.__version__), indent=2))
    log = open(out / 'training.csv', 'w'); log.write('epoch,loss,share_256,seconds\n')
    start = time.time()
    for epoch in range(1, a.epochs + 1):
        net.train(); total = 0.0; big = 0
        order = list(range(n)); random.shuffle(order)
        for i in range(0, n, a.batch):
            ids = order[i:i + a.batch]
            side = random.choice(a.sides); big += side != a.sides[0]
            u, v = data[side][0][ids].to(dev), data[side][1][ids].to(dev)
            for dim in (2, 3):
                if random.random() < .5:
                    u, v = u.flip(dim), v.flip(dim)
            u = (u * random.uniform(.9, 1.1) + random.uniform(-.1, .1)).clamp(-1, 1)
            u, v = augment(u, v)
            opt.zero_grad(set_to_none=True)
            loss = loss_v3(net(u), v)
            loss.backward(); opt.step()
            total += loss.item() * len(ids)
        sched.step()
        steps = (n + a.batch - 1) // a.batch
        log.write(f'{epoch},{total / n:.5f},{big / steps:.3f},{time.time() - start:.1f}\n'); log.flush()
        print(epoch, round(total / n, 4), round(time.time() - start), flush=True)
    torch.save(net.state_dict(), out / 'complete.pt')


if __name__ == '__main__':
    main()
