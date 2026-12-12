"""Sensitivity study of top-1% logit support, fixed after the initial peak study."""
import numpy as np
import torch
from torch.nn import functional as F
from dual_scale import cutoff,images,read,write_csv,cohorts,archive,load_net,DATA,OUT,assess,grouped_ci
from recovery_eval import forward
from prepare import ROOT

@torch.no_grad()
def compute(m,x,device):
    z=torch.cat([F.interpolate(m(v.to(device),base_only=True),160,mode='bilinear',align_corners=False).cpu()
                 for v in x.split(8)])
    return z>0,z.flatten(1).topk(256,dim=1).values.mean(1)

def main():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cache=np.load(DATA/'recovery_eval.npz')
    cal=cache['cal']
    x,big=images(cache['small']),images(cache['large'])
    test=[r for r in read(OUT/'normal_split.csv') if r['split']=='test']
    sets=[*cohorts(),archive(),('Normal',x[~cal],torch.zeros(sum(~cal),1,160,160),
                                [r['id'] for r in test],[r['group'] for r in test],None)]
    dest=OUT/'dual_scale'
    records,metrics,params=[],[],[]
    for seed in (7,17,27):
        m,_,_=load_net('v3',seed,device)
        a,b=[compute(m,u[cal],device)[1] for u in (x,big)]
        t1,t2,t=[cutoff(z.numpy()) for z in (a,b,torch.maximum(a,b))]
        assert min(t1,t2,t)>0
        params.append(dict(seed=seed,low=t1,high=t2,joint=t))
        for name,u,y,ids,groups,_ in sets:
            v=big[~cal] if name=='Normal' else images(cache[name])
            p,h=compute(m,u,device)
            q,k=compute(m,v,device)
            def flag(scores,th):
                return (scores>th)[:,None,None,None]
            first=p&flag(h,t)
            second=q&flag(k,t)
            joint=torch.where(flag(h,t),first,second)
            rev=torch.where(flag(k,t),second,first)
            assert torch.equal(joint.flatten(1).any(1),rev.flatten(1).any(1))
            for policy,pred in [('low',p&flag(h,t1)),('high',q&flag(k,t2)),('first',first),
                                ('joint',joint),('reverse',rev)]:
                assess(name,seed,policy,ids,groups,pred,p,y.bool(),records,metrics)
                metrics[-1]['retry']=int((h<=t).sum())
        print('seed',seed,flush=True)
    write_csv(dest/'support_metrics.csv',metrics)
    write_csv(dest/'support_cases.csv',records)
    write_csv(dest/'support_cutoffs.csv',params)

if __name__=='__main__':
    main()
