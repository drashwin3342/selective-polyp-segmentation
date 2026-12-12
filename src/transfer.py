"""Paired threshold transport. Cache only sufficient statistics and scores."""
import time,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from prepare import ROOT,DATA,OUT
from lraspp_study import Control
from study_v3 import load_net
from recovery_eval import images,cutoff
from evaluate import write_csv

D=OUT/'transfer'
SEEDS=(7,17,27)
MODELS=('v3','lraspp')
SETS=('CVC-300','CVC-ClinicDB','CVC-ColonDB','PolypGen')
def model(key,s,dev):
    if key=='v3':return load_net('v3',s,dev)[0]
    m=Control()
    m.load_state_dict(torch.load(ROOT/f'weights/lraspp_seed{s}/control.pt',map_location='cpu'))
    return m.to(dev).eval()

def scores(z):
    return z.flatten(1).topk(256,1).values.mean(1)
def grid(m,x):
    return F.interpolate(m(x,base_only=True),160,mode='bilinear',align_corners=False)
def joint(a,b,floor=-np.inf):
    return np.maximum(a,np.where(a>floor,b,-np.inf))
def threshold(z,alpha=.1):
    return max(0,cutoff(z,alpha))
def policy(a,b,t,floor=-np.inf):
    retry=(a<=t)&(a>floor)
    pick=np.where(a>t,1,np.where(retry&(b>t),2,0))
    assert np.array_equal(pick>0,joint(a,b,floor)>t)
    return pick,retry
@torch.no_grad()
def online(m,x,big,t,floor=-2):
    # The high image may be a callable for deferred loading.
    assert x.size(0)==1
    z=grid(m,x)
    a=float(scores(z)[0])
    if a>t:return z>0,1
    if a<=floor:return torch.zeros_like(z,dtype=torch.bool),0
    u=grid(m,big() if callable(big) else big)
    if float(scores(u)[0])>t:return u>0,2
    return torch.zeros_like(u,dtype=torch.bool),0

@torch.no_grad()
def infer(m,x,y,dev):
    seq=[]
    for i in range(0,len(x),8):
        z=grid(m,images(x[i:i+8]).to(dev))
        pred=z>0
        area=pred.sum((1,2,3))
        gt=torch.as_tensor(y[i:i+8],device=dev)[:,None]
        tp=(pred & gt).sum((1,2,3))
        pk=F.avg_pool2d(z.sigmoid(),3,1).flatten(1).amax(1)
        seq.append(torch.stack((scores(z),pk,area,tp),1).cpu().numpy())
    return np.concatenate(seq).T

def macs(m,side,dev):
    totals=[]
    def count(layer,inp,out):
        totals.append(out.numel()*layer.weight[0].numel())
    handles=[l.register_forward_hook(count) for l in m.modules() if isinstance(l,torch.nn.Conv2d)]
    with torch.no_grad():m(torch.zeros(1,3,side,side,device=dev),base_only=True)
    for h in handles:h.remove()
    return sum(totals)

def main(keys):
    D.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    for key in keys:
        if key=='Cecum':
            d=np.load(DATA/'recovery_eval.npz')
            x,big=d['small'],d['large']
            groups=np.where(d['cal'],'cal','test')
            ids=np.arange(len(x))
            y=np.zeros((len(x),160,160),bool)
        else:
            d=np.load(DATA/(key+'.npz'))
            x,big,y,groups,ids=[d[k] for k in ('x','big','y','groups','ids')]
        for net in MODELS:
            for seed in SEEDS:
                path=D/f'{key}_{net}_{seed}.csv'
                if path.exists():continue
                m=model(net,seed,dev)
                if key=='Cecum' and seed==7:
                    print(net,[macs(m,n,dev) for n in (160,256)])
                    write_csv(D/(net+'_cost.csv'),[dict(side=n,mac=macs(m,n,dev),params=sum(p.numel() for p in m.parameters())) for n in (160,256)])
                a,p,u,h=infer(m,x,y,dev)
                b,q,v,j=infer(m,big,y,dev)
                size=y.sum((1,2))
                rows=[dict(id=k,group=groups[i],truth=size[i],lo=a[i].item(),hi=b[i].item(),
                           pklo=p[i].item(),pkhi=q[i].item(),area1=int(u[i]),area2=int(v[i]),tp1=int(h[i]),tp2=int(j[i])) for i,k in enumerate(ids)]
                write_csv(path,rows)
                print(key,net,seed,len(ids))
                del m
        del x,big,y
if __name__=='__main__':main(sys.argv[1:] or ('Cecum',*SETS))
