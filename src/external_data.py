"""Rebuild the external transfer cohorts and audit archive correspondence."""
import io,json,csv,tarfile,hashlib,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from prepare import thumb,DATA,OUT
from evaluate import write_csv

dest=OUT/'transfer'
dest.mkdir(exist_ok=True)
def pg_pairs():
    root=DATA/'pg_parts'
    class Blocks:
        i=0
        f=None
        def read(self,n):
            if self.f is None:
                self.f=(root/str(self.i)).open('rb')
                self.i+=16000000
            buf=self.f.read(n)
            if len(buf)<n:
                self.f.close()
                self.f=None
                buf+=self.read(n-len(buf))
            return buf
    expected=set()
    targets={}
    with tarfile.open(fileobj=Blocks(),mode='r|') as a:
        for m in a:
            path=Path(m.name)
            if path.name=='split.json':
                expected={k for k,v in json.load(a.extractfile(m)).items() if v=='validation'}
                assert len(expected)==1608
            if '/validation/' not in m.name or not m.isfile() or path.suffix!='.png':continue
            assert path.stem in expected
            if path.parent.name=='targets':
                targets[path.stem]=a.extractfile(m).read()
            if path.parent.name=='references':
                yield path.stem,a.extractfile(m).read(),targets.pop(path.stem)
                expected.remove(path.stem)
                if not expected:break
    assert not expected and not targets

def decode(pair):
    key,x,y=pair
    a=Image.open(io.BytesIO(x)).convert('RGB')
    b=Image.open(io.BytesIO(y)).convert('RGB').getchannel('G')
    assert a.size==b.size,(key,a.size,b.size)
    mask=np.asarray(b.resize((160,160),Image.Resampling.NEAREST))>=128
    meta=dict(id=key,image_sha256=hashlib.sha256(x).hexdigest(),mask_sha256=hashlib.sha256(y).hexdigest(),
              original=int(b.getextrema()[1]>=128),pixels=int(mask.sum()))
    return meta,*(np.asarray(a.resize((s,s),Image.Resampling.BILINEAR)) for s in (160,256)),mask

def process(key):
    if key=='PolypGen':
        pairs=pg_pairs()
    else:
        d=DATA/'cvc_public'/key
        pairs=((p.stem,p.read_bytes(),(d/'masks'/p.name).read_bytes()) for p in sorted((d/'images').glob('*.png')))
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        import itertools
        while True:
            batch=list(itertools.islice(pairs,40))
            if not batch:break
            rows.extend(pool.map(decode,batch))
    meta,x,big,y=zip(*rows)
    x,big,y=map(np.stack,(x,big,y))
    ids=np.array([r['id'] for r in meta])
    assert len(set(ids))==len(ids)
    def thumbs(a):return np.stack([thumb(Image.fromarray(z)) for z in a])
    t=thumbs(x)
    if key=='CVC-ColonDB' and (DATA/'colon_archive.npz').is_file():
        d=np.load(DATA/'colon_archive.npz')
        dist=cdist(t,thumbs(d['x']),'cityblock')/3072
        lookup={s:i for i,s in enumerate(d['ids'])}
        match=np.array([lookup[k+'_colon'] for k in ids])
        direct=dist[np.arange(len(ids)),match]
        paired=d['y'][match].astype(bool)
        dice=2*(paired&y).sum((1,2))/(paired.sum((1,2))+y.sum((1,2)))
        rows=[dict(public_id=k,archive_id=a,mae=m,dice=q) for k,a,m,q in zip(ids,d['ids'][match],direct,dice)]
        write_csv(dest/'mapping.csv',rows)
        print('matches',len(set(match)),direct.max(),dice.mean(),dice.min(),(dice<.9).sum())
    if key=='PolypGen':
        groups=[k.split('_')[1] for k in ids]
        print('label conflicts',sum((k.startswith('positive')!=bool(r['original'])) for k,r in zip(ids,meta)))
    else:
        _,groups=connected_components(cdist(t,t,'cityblock')/3072<8,directed=False)
    near=cdist(t,thumbs(np.load(DATA/'pilot.npz')['x']),'cityblock').min(1)/3072
    norm=cdist(t,thumbs(np.load(DATA/'recovery_eval.npz')['small']),'cityblock').min(1)/3072
    keep=(near>=8)&(norm>=8)
    for i,r in enumerate(meta):
        r.update(group=groups[i],kvasir_mae=near[i],cecum_mae=norm[i],keep=int(keep[i]))
    write_csv(dest/(key+'.csv'),list(meta))
    print(key,len(ids),len(set(groups)),len(set(r['image_sha256'] for r in meta)),sum(r['original'] for r in meta),sum(y.reshape(len(y),-1).any(1)),near.min(),norm.min(),keep.sum())
    np.savez(DATA/(key+'.npz'),ids=ids[keep],x=x[keep],big=big[keep],y=y[keep],groups=np.array(groups)[keep])

if __name__=='__main__':
    for key in sys.argv[1:] or ['CVC-300','CVC-ClinicDB','CVC-ColonDB','PolypGen']:
        process(key)
