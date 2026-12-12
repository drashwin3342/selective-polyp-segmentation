"""Exploratory archive pairing only. Refuse a mismatched mask series."""
from pathlib import Path
import argparse, hashlib
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from prepare import DATA, OUT, thumb
from evaluate import write_csv
from external import collect

def mask(f):
    return np.asarray(Image.open(f).convert('L').resize((160,160),Image.Resampling.NEAREST))>=128

def main():
    parser=argparse.ArgumentParser()
    for key in ('images','masks256','masks192'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    paths=collect(a.images,{'.jpg'})
    assert set(paths)=={f'{i}_colon' for i in range(1,381)}
    rows,x,y,t=[],[],[],[]
    for j,key in enumerate(sorted(paths)):
        f=paths[key]
        m=a.masks256/f'{j}.png'
        n=a.masks192/f'{j}.png'
        gt=mask(m)
        second=mask(n)
        overlap=2*(gt & second).sum()/max(gt.sum()+second.sum(),1)
        im=Image.open(f).convert('RGB').resize((160,160),Image.Resampling.BILINEAR)
        x.append(np.array(im))
        t.append(thumb(im))
        y.append(gt)
        frac=(np.asarray(Image.open(m).convert('L'))>=128).mean()
        label=int(f.parent.name)
        rows.append(dict(id=key,index=j,area=frac,original_bin=label,
                         bin_match=int(np.digitize(frac,[.01,.1,.25,.5])==label),
                         mask_agreement=overlap,image_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                         mask_sha256=hashlib.sha256(m.read_bytes()).hexdigest()))
    for other in ('pilot','etis'):
        dev=[thumb(Image.fromarray(arr)) for arr in np.load(DATA/(other+'.npz'))['x']]
        nearest=cdist(t,dev,metric='cityblock').min(1)/len(t[0])
        print(other,nearest.min(),(nearest<8).sum())
        for row,dist in zip(rows,nearest):
            row[other+'_mae']=dist
    matches=sum(r['bin_match'] for r in rows)
    agreement=np.array([r['mask_agreement'] for r in rows])
    print(matches,agreement.mean(),agreement.min(),sum(not m.any() for m in y))
    write_csv(OUT/'colon_archive.csv',rows)
    if matches<375 or agreement.mean()<.93 or not all(m.any() for m in y):
        raise ValueError('Insufficient corroboration for exploratory pairing')
    keep=[j for j,r in enumerate(rows) if min(r['pilot_mae'],r['etis_mae'])>=8]
    np.savez(DATA/'colon_archive.npz',x=np.array(x)[keep],y=np.array(y)[keep],ids=[rows[j]['id'] for j in keep])
if __name__=='__main__':
    main()
