"""Batch-one inference for the calibrated two-scale rule."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transfer import SEEDS, MODELS, model, online, images
from transfer_summary import read

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    p.add_argument('--output', type=Path, required=True, help='New local output folder')
    p.add_argument('--model', choices=MODELS, default='v3')
    p.add_argument('--seed', type=int, choices=SEEDS, default=7)
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    device = 'cuda' if not a.cpu and torch.cuda.is_available() else 'cpu'
    net = model(a.model, a.seed, device)
    row = next(r for r in read('thresholds') if r['model']==a.model and int(r['seed'])==a.seed)
    t = float(row['gated'])
    with Image.open(a.image) as f:
        rgb = f.convert('RGB')
    def prepare(side):
        view = rgb.resize((side,side),Image.Resampling.BILINEAR)
        return images(np.array(view)[None]).to(device)
    retry = False
    def high():
        nonlocal retry
        retry = True
        return prepare(256)
    mask, pick = online(net, prepare(160), high, t, floor=-2.)
    grid = Image.fromarray(mask[0,0].cpu().numpy().astype(np.uint8)*255)
    a.output.mkdir(parents=True,exist_ok=False)
    grid.save(a.output/'mask_160.png')
    grid.resize(rgb.size, Image.Resampling.NEAREST).save(a.output/'mask_original_size.png')
    info = dict(model=a.model,seed=a.seed,device=device,threshold=t,floor=-2,
                retry=retry,selection=['empty','160','256'][pick],pixels=int(mask.sum().item()))
    result = json.dumps(info,indent=2)
    (a.output/'decision.json').write_text(result,encoding='utf8')
    print(result)

if __name__ == '__main__':
    main()
