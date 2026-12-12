"""Read only named, verified source images. Predictions are evaluated at 160 px."""
import io, zipfile, hashlib, argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from compare import read,cohorts
from study_v3 import archive
from prepare import DATA,OUT,MANIFEST,thumb
from evaluate import write_csv

def rgb(buf):
    im=Image.open(io.BytesIO(buf)).convert('RGB')
    return np.asarray(im.resize((256,256),Image.Resampling.BILINEAR))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('etis',type=Path)
    p.add_argument('colon',type=Path)
    a=p.parse_args()
    extra={}
    for name,_,_,ids,_,_ in [*cohorts(),archive()]:
        if name=='Kvasir':
            with zipfile.ZipFile(DATA/'kvasir-seg.zip') as z:
                xs=[rgb(z.read('Kvasir-SEG/images/'+i+'.jpg')) for i in ids]
        else:
            files={f.stem:f for f in (a.etis if name=='ETIS' else a.colon).rglob('*.jpg')}
            rows=read(OUT/('etis_manifest.csv' if name=='ETIS' else 'colon_archive.csv'))
            hashes={r['id']:r['image_sha256'] for r in rows}
            xs=[]
            for i in ids:
                b=files[i].read_bytes()
                assert hashlib.sha256(b).hexdigest()==hashes[i]
                xs.append(rgb(b))
        extra[name]=np.stack(xs)
        extra[name+'_id']=np.asarray(ids)
    records=read(OUT/'normal_controls.csv')
    small,large,th=[],[],[]
    for r in records:
        b=(DATA/'normal_cecum'/(r['id']+'.jpg')).read_bytes()
        assert hashlib.sha256(b).hexdigest()==r['sha256']
        im=Image.open(io.BytesIO(b)).convert('RGB')
        small.append(np.asarray(im.resize((160,160),Image.Resampling.BILINEAR)))
        large.append(rgb(b))
        th.append(thumb(im))
    _,g=connected_components(cdist(th,th,'cityblock')/3072<8,directed=False)
    groups=np.unique(g)
    np.random.default_rng(2026).shuffle(groups)
    cal=np.isin(g,groups[:len(groups)//2])
    for r,k,c in zip(records,g,cal):
        r.update(group=k,split='cal' if c else 'test')
    for key in ('pilot','etis','colon_archive'):
        ref=[thumb(Image.fromarray(z)) for z in np.load(DATA/(key+'.npz'))['x']]
        near=cdist(th,ref,'cityblock').min(1)/3072
        print(key,near.min())
        assert near.min()>=8
    write_csv(OUT/'normal_split.csv',records)
    print('negative groups',len(groups),'cal',cal.sum(),'test',(~cal).sum())
    np.savez(DATA/'recovery_eval.npz',**extra,small=small,large=large,cal=cal,group=g)
if __name__=='__main__':
    main()
