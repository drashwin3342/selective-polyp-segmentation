"""Prepare ETIS from local RGB images and same-stem annotated masks. No fitting."""
from pathlib import Path
import argparse,hashlib
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from prepare import DATA, OUT, thumb
from evaluate import write_csv

def collect(root,suffixes):
    files={}
    for f in root.rglob('*'):
        if f.suffix.lower() in suffixes:
            if f.stem in files:
                raise ValueError(f'Duplicate id {f.stem}')
            files[f.stem]=f
    return files

def main():
    p=argparse.ArgumentParser()
    p.add_argument('images',type=Path)
    p.add_argument('masks',type=Path)
    p.add_argument('--check-size-labels',action='store_true')
    a=p.parse_args()
    images=collect(a.images,{'.jpg','.jpeg','.png','.tif','.tiff'})
    masks=collect(a.masks,{'.jpg','.png','.tif','.tiff'})
    if images.keys()!=masks.keys() or len(images)!=196:
        raise ValueError('Expected 196 ETIS pairs with matching IDs')
    rows,x,y,t=[],[],[],[]
    for key in sorted(images):
        im=Image.open(images[key]).convert('RGB')
        gt=Image.open(masks[key]).convert('L')
        if im.size!=gt.size:
            raise ValueError(f'Image and mask dimensions differ for {key}')
        frac=(np.asarray(gt)>=128).mean()
        if a.check_size_labels:
            assert np.digitize(frac,[.01,.1,.25,.5])==int(images[key].parent.name)
        rgb=im.resize((160,160),Image.Resampling.BILINEAR)
        x.append(np.array(rgb))
        t.append(thumb(rgb))
        y.append(np.asarray(gt.resize((160,160),Image.Resampling.NEAREST))>=128)
        rows.append(dict(id=key,foreground=frac,
                         image_sha256=hashlib.sha256(images[key].read_bytes()).hexdigest(),
                         mask_sha256=hashlib.sha256(masks[key].read_bytes()).hexdigest()))
    ref=np.load(DATA/'pilot.npz')['x']
    dev=[thumb(Image.fromarray(arr)) for arr in ref]
    nearest=cdist(t,dev,metric='cityblock').min(1)/len(t[0])
    pairs=cdist(t,t,metric='cityblock')/len(t[0])
    np.fill_diagonal(pairs,np.inf)
    for row,dist,other in zip(rows,nearest,pairs.min(1)):
        row.update(kvasir_mae=dist,within_mae=other)
    write_csv(OUT/'etis_manifest.csv',rows)
    print('Min Kvasir MAE',nearest.min(),'min internal MAE',pairs.min(),'empty masks',sum(not m.any() for m in y))
    assert nearest.min()>=8 and all(m.any() for m in y)
    np.savez(DATA/'etis.npz',x=x,y=y,ids=[r['id'] for r in rows])

if __name__=='__main__':
    main()
