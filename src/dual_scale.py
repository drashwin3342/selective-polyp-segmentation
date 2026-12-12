"""Post hoc study: calibrate the joint score and implement exact early exit."""
import time, json, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from recovery_eval import images,forward,cutoff,assess
from compare import read,write_csv,cohorts
from prepare import OUT,DATA
from study_v3 import archive,load_net

def peak(p):
    return F.avg_pool2d(p,3,1).flatten(1).amax(1)

def accept(p,t):
    return (p>.5)&(peak(p)>t)[:,None,None,None]

def cascade(p,q,t):
    first=accept(p,t)
    go=~first.flatten(1).any(1)
    return first|(go[:,None,None,None]&accept(q,t)),go

@torch.no_grad()
def online(net,x,big,t):
    if len(x)!=1:
        raise ValueError('online timing is batch one')
    a=accept(net(x,base_only=True).sigmoid(),t)
    if bool(a.any()):
        return a,False
    q=F.interpolate(net(big,base_only=True),160,mode='bilinear',align_corners=False).sigmoid()
    return accept(q,t),True

def grouped_ci(d,group):
    _,g=np.unique(group,return_inverse=True)
    n=g.max()+1
    w=np.random.default_rng(2026).multinomial(n,np.ones(n)/n,size=5000)[:,g]
    v=(w@d)/w.sum(1)
    return np.quantile(v,[.025,.975])

def main():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cache=np.load(DATA/'recovery_eval.npz')
    cal=cache['cal']
    x,big=images(cache['small']),images(cache['large'])
    test=[r for r in read(OUT/'normal_split.csv') if r['split']=='test']
    sets=[*cohorts(),archive(),('Normal',x[~cal],torch.zeros(sum(~cal),1,160,160),
                                [r['id'] for r in test],[r['group'] for r in test],None)]
    out=OUT/'dual_scale'
    out.mkdir(exist_ok=True)
    records,metrics,params,timing=[],[],[],[]
    for s in (7,17,27):
        model,_,_=load_net('v3',s,device)
        a,b=[peak(forward(model,u[cal],device,True)) for u in (x,big)]
        # Fixed scores and grid before evaluation. Same normal images at both scales.
        t1,t2,t=[cutoff(z.numpy()) for z in (a,b,torch.maximum(a,b))]
        params.append(dict(seed=s,low=t1,high=t2,joint=t))
        for name,u,y,ids,group,unique in sets:
            v=big[~cal] if name=='Normal' else images(cache[name])
            p=forward(model,u,device,True)
            q=forward(model,v,device,True)
            joint,go=cascade(p,q,t)
            assert torch.equal(joint.flatten(1).any(1),torch.maximum(peak(p),peak(q))>t)
            highfirst,_=cascade(q,p,t)
            methods={'base':p>.5,'low':accept(p,t1),'high':accept(q,t2),'joint':joint,
                     'high_first':highfirst,'naive':accept(p,t1)|((peak(p)<=t1)[:,None,None,None]&accept(q,t2)),
                     'joint_first':accept(p,t)}
            for policy,pred in methods.items():
                assess(name,s,policy,ids,group,pred,p>.5,y.bool(),records,metrics)
                metrics[-1].update(retry=int(go.sum()) if policy=='joint' else '',
                                    unique_dice='',iou='')
                if name!='Normal':
                    dice=np.array([r['dice'] for r in records[-len(ids):]])
                    _,idx,cnt=np.unique(unique,return_inverse=True,return_counts=True)
                    metrics[-1]['unique_dice']=np.average(dice,weights=1/cnt[idx])
                    metrics[-1]['iou']=np.mean(dice/(2-dice))
            if s==7:
                def sync():
                    if device=='cuda':
                        torch.cuda.synchronize()
                for mode in ('low','high','joint'):
                    ticks=[]
                    disagreements=0
                    for i in range(-5,len(u)):
                        k=max(i,0)
                        low=u[k:k+1].to(device)
                        high=v[k:k+1].to(device)
                        sync()
                        start=time.perf_counter()
                        with torch.no_grad():
                            if mode=='joint':
                                mask,_=online(model,low,high,t)
                            elif mode=='low':
                                mask=accept(model(low,base_only=True).sigmoid(),t1)
                            else:
                                mask=accept(F.interpolate(model(high,base_only=True),160,mode='bilinear',align_corners=False).sigmoid(),t2)
                        sync()
                        if i>=0:
                            ticks.append(1000*(time.perf_counter()-start))
                            disagreements+=int(bool(mask.any())!=bool(methods[mode][k].any()))
                    timing.append(dict(dataset=name,policy=mode,median=np.median(ticks),mean=np.mean(ticks),
                                       p95=np.percentile(ticks,95),presence_differences=disagreements))
            print(name,s,int(go.sum()),flush=True)
    for key,rows in [('cases',records),('metrics',metrics),('cutoffs',params),('latency',timing)]:
        write_csv(out/(key+'.csv'),rows)
    ci=[]
    for name,_,_,ids,groups,_ in sets:
        if name=='Normal':
            continue
        for p in ('low','high','base','joint_first','high_first'):
            def values(k):
                rr=[r for r in records if r['dataset']==name and r['policy']==k]
                assert [r['id'] for r in rr]==ids*3
                return np.array([r['dice'] for r in rr]).reshape(3,-1).mean(0)
            delta=values('joint')-values(p)
            l,h=grouped_ci(delta,groups)
            ci.append(dict(dataset=name,contrast=p,delta=delta.mean(),lo=l,hi=h))
    write_csv(out/'paired.csv',ci)

if __name__=='__main__':
    main()
