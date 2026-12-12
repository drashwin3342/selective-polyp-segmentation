"""Additional student comparison and batch-one timing on the external cohort."""
import time
import torch
import numpy as np
from transfer import model,load_net,grid,D,images,online,DATA,scores,threshold,write_csv,infer
from transfer_summary import collect,read,arr
class Student(torch.nn.Module):
    def __init__(self,key,dev):
        super().__init__()
        self.net=load_net(key,7,dev)[0]
    def forward(self,x,base_only=True):
        return self.net(x)['base']

def student(dev,x,big,y):
    d=np.load(DATA/'recovery_eval.npz')
    rows=[]
    for key in ('v2','v2kd'):
        m=Student(key,dev).eval()
        for side,source,cal in [(160,x,d['small']),(256,big,d['large'])]:
            a,_,u,h=infer(m,source,y,dev)
            b=infer(m,cal,np.zeros((100,160,160),bool),dev)[0]
            t=threshold(b[d['cal']])
            area=y.sum((1,2))
            pos=area>0
            dice=2*h/np.maximum(1,u+area)
            write_csv(D/f'{key}_{side}.csv',[dict(index=i,score=float(a[i]),dice=float(dice[i]),area=int(u[i]),positive=int(pos[i])) for i in range(len(a))])
            rows.append(dict(model=key,side=side,seed=7,params=sum(p.numel() for p in m.parameters()),threshold=t,
                 dice=(dice*(a>t))[pos].mean(),alarm=(a[~pos]>t).mean(),raw=dice[pos].mean()))
    write_csv(D/'students.csv',rows)

@torch.no_grad()
def timing(dev,x,big,y):
    ticks=[]
    truth=y.reshape(len(y),-1).any(1)
    subset=np.random.default_rng(2026).choice(len(y),256,replace=False)
    first=images(x[subset]).to(dev)
    second=images(big[subset]).to(dev)
    def sync():
        if dev=='cuda':torch.cuda.synchronize()
    for key in ('v3','lraspp'):
        m=model(key,7,dev)
        params=next(r for r in read('thresholds') if r['model']==key and r['seed']=='7')
        for policy in ('low','full','gated','high'):
            t=float(params[policy])
            for i in range(-10,len(subset)):
                k=max(i,0)
                a,b=first[k:k+1],second[k:k+1]
                sync()
                st=time.perf_counter()
                if policy in ('low','high'):
                    z=grid(m,a if policy=='low' else b)
                    present=float(scores(z)[0])>t
                    mask=z>0 if present else torch.zeros_like(z,dtype=torch.bool)
                else:
                    mask,_=online(m,a,b,t,-2 if policy=='gated' else -np.inf)
                sync()
                elapsed=(time.perf_counter()-st)*1000
                if i>=0:ticks.append(dict(model=key,policy=policy,index=subset[i],positive=int(truth[subset[i]]),elapsed_ms=elapsed,alarm=int(bool(mask.any()))))
            print(key,policy,np.median([r['elapsed_ms'] for r in ticks[-len(subset):]]))
    write_csv(D/'timing.csv',ticks)
if __name__=='__main__':
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    cache=np.load(DATA/'PolypGen.npz')
    x,big,y=cache['x'],cache['big'],cache['y']
    keep=np.char.startswith(cache['ids'],'negative_')|y.reshape(len(y),-1).any(1)
    x,big,y=x[keep],big[keep],y[keep]
    student(dev,x,big,y)
    timing(dev,x,big,y)
