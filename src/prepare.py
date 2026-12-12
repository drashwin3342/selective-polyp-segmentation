"""Build aligned Kvasir-SEG arrays and a grouped development manifest."""
from pathlib import Path
import argparse, csv, io, zipfile, hashlib
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
OUT = ROOT/'results'
MANIFEST = OUT/'split.csv'

def thumb(im):
    return np.asarray(im.convert('RGB').resize((32,32),Image.Resampling.BILINEAR),float).ravel()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive-images',type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    path = DATA/'kvasir-seg.zip'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    names, images, masks, thumbs = [], [], [], []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.startswith('Kvasir-SEG/images/') or not name.endswith('.jpg'):
                continue
            im = Image.open(io.BytesIO(z.read(name))).convert('RGB')
            gt = Image.open(io.BytesIO(z.read(name.replace('/images/','/masks/')))).convert('L')
            assert im.size == gt.size, name
            names.append(Path(name).stem)
            thumbs.append(thumb(im))
            images.append(np.asarray(im.resize((160,160),Image.Resampling.BILINEAR)))
            masks.append(np.asarray(gt.resize((160,160),Image.Resampling.NEAREST))>=128)
    assert len(set(names)) == len(names) == 1000 and all(m.any() for m in masks)
    if args.archive_images:
        if MANIFEST.exists():
            raise FileExistsError('Preserve the existing manifest. Omit --archive-images to reuse it.')
        old = [thumb(Image.open(f)) for f in sorted(args.archive_images.glob('*.jpg'))]
        assert len(old)==100
        dist = cdist(old,thumbs,'cityblock')/len(old[0])
        matched = dist.argmin(1)
        print('unique matches, worst thumbnail MAE',len(set(matched)),dist.min(1).max())
        assert len(set(matched))==100 and dist.min(1).max()<5
        near = cdist(thumbs,thumbs,'cityblock')/len(old[0]) < 8
        _, groups = connected_components(near,directed=False)
        blocked = set(groups[matched])
        eligible = np.array(sorted(set(groups)-blocked))
        np.random.default_rng(2026).shuffle(eligible)
        roles = {}
        for role, subset in zip(['train','judge','calibration','pilot'],np.split(eligible,[int(len(eligible)*i) for i in (.65,.8,.9)])):
            roles.update({g:role for g in subset})
        with MANIFEST.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['id','group','split'])
            w.writerows((n,g,roles.get(g,'excluded')) for n,g in zip(names,groups))
    with MANIFEST.open() as f:
        rows=list(csv.DictReader(f))
    assert names==[r['id'] for r in rows]
    assert len({(r['group'],r['split']) for r in rows})==len({r['group'] for r in rows})
    print('archive SHA256',digest)
    from collections import Counter
    print(Counter(r['split'] for r in rows))
    np.savez(DATA/'pilot.npz',x=images,y=masks,ids=names,sha=digest)

if __name__=='__main__':
    main()
