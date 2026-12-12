"""Prepare both cecum input sizes without the historical ETIS or ColonDB archives."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from prepare import DATA, OUT

def main():
    with (OUT / 'normal_split.csv').open(newline='') as f:
        records = list(csv.DictReader(f))
    cal = np.array([r['split'] == 'cal' for r in records])
    if len(records) != 100 or int(cal.sum()) != 50 or len({r['sha256'] for r in records}) != 100:
        raise ValueError('Unexpected cecum split')
    if {r['group'] for r in records if r['split']=='cal'} & {r['group'] for r in records if r['split']=='test'}:
        raise ValueError('Calibration and test groups overlap')
    arrays = {160: [], 256: []}
    for row in records:
        source = DATA / 'normal_cecum' / (row['id'] + '.jpg')
        if hashlib.sha256(source.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Unexpected bytes in {source.name}')
        with Image.open(source) as image:
            rgb = image.convert('RGB')
            for side, frames in arrays.items():
                frames.append(np.asarray(rgb.resize((side, side), Image.Resampling.BILINEAR)))
    target = DATA / 'recovery_eval.npz'
    if target.exists():
        raise FileExistsError('Preserve the existing array. Start a fresh workspace.')
    np.savez(target,small=arrays[160],large=arrays[256],cal=cal,
             group=np.array([int(r['group']) for r in records]))
    print('Verified all 100 cecum inputs and the 50/50 split.')

if __name__ == '__main__':
    main()
