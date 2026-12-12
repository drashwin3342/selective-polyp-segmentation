"""Paired evaluation of empty-mask recovery, using a held-out normal calibration set."""
import argparse, math, hashlib, json, time
import numpy as np
import torch
from torch.nn import functional as F
from prepare import DATA,ROOT,OUT
from evaluate import write_csv
from compare import read,cohorts
from study_v3 import archive,load_net
from recovery_train import Localizer

def images(x):
    return torch.from_numpy(x).permute(0,3,1,2).float()/127.5-1

def cutoff(scores,alpha=.10):
    k=math.ceil((len(scores)+1)*(1-alpha))
    return float(np.sort(scores)[k-1]) if k<=len(scores) else float('inf')

def decision_score(base,prob):
    local=F.avg_pool2d(prob,3,1)
    return torch.where(base.flatten(1).any(1),0.,local.flatten(1).amax(1))

def combine(base,prob,t):
    score=decision_score(base,prob)
    return base | ((prob>.5)&(score>t)[:,None,None,None])

@torch.no_grad()
def forward(net,x,device,primary):
    result=[]
    for u in x.split(8):
        u=u.to(device)
        z=net(u,base_only=True) if primary else net(u)[0]
        result.append(F.interpolate(z,160,mode='bilinear',align_corners=False).sigmoid().cpu())
    return torch.cat(result)

def assess(name,s,policy,ids,groups,pred,base,truth,records,summary):
    size=truth.sum((1,2,3)).numpy()
    tp=(pred&truth).sum((1,2,3)).numpy()
    area=pred.sum((1,2,3)).numpy()
    empty=~base.flatten(1).any(1).numpy()
    new=empty&(area>0)
    dice=2*tp/np.maximum(area+size,1)
    small=size<.05*160**2
    negative=name=='Normal'
    for i,key in enumerate(ids):
        records.append(dict(dataset=name,seed=s,policy=policy,id=key,group=groups[i],empty=int(empty[i]),
                            pred=area[i],tp=tp[i],gt=size[i],dice=dice[i] if not negative else ''))
    summary.append(dict(dataset=name,seed=s,policy=policy,n=len(ids),base_empty=empty.sum(),
                 inserted=new.sum(),any_recovery=(new&(tp>0)).sum(),dice50=(new&(dice>=.5)).sum(),
                 false_insertions=(new&(tp==0)).sum(),zero=(tp==0).sum() if not negative else '',
                 nonempty=(area>0).sum(),dice=dice.mean() if not negative else '',
                 small=dice[small].mean() if not negative else '',fpr=(area-tp).sum()/(len(ids)*25600-size.sum())))

def get_aux(tag,device):
    model=Localizer()
    path=ROOT/'weights'/tag/'localizer.pt'
    model.load_state_dict(torch.load(path,map_location='cpu'))
    return model.eval().to(device)

@torch.no_grad()
def time_routes(m,a,x,big,t,device):
    # Natural batch-one branch. Inputs already on device.
    def sync():
        if device=='cuda':
            torch.cuda.synchronize()
    times=[]
    for i in range(-10,len(x)):
        u=x[i:i+1] if i>=0 else x[:1]
        v=big[i:i+1] if i>=0 else big[:1]
        u,v=u.to(device),v.to(device)
        sync()
        start=time.perf_counter()
        b=m(u,base_only=True)>0
        if not bool(b.any()):
            prob=F.interpolate(a(v)[0],160,mode='bilinear',align_corners=False).sigmoid()
            b=combine(b,prob,t)
        sync()
        if i>=0:
            times.append(1000*(time.perf_counter()-start))
    return np.median(times),np.percentile(times,95),np.mean(times)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[7,17,27])
    args=parser.parse_args()
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=OUT/'recovery'
    out.mkdir(exist_ok=True)
    cache=np.load(DATA/'recovery_eval.npz')
    cal=cache['cal']
    small,big=images(cache['small']),images(cache['large'])
    neg=read(OUT/'normal_split.csv')
    assert np.array_equal(cal,[r['split']=='cal' for r in neg])
    test=[r for r in neg if r['split']=='test']
    sets=[*cohorts(),archive(),('Normal',small[~cal],torch.zeros(sum(~cal),1,160,160),
                                [r['id'] for r in test],[r['group'] for r in test],None)]
    records,summary,bounds,latency=[],[],[],[]
    for s in args.seeds:
        m,_,_=load_net('v3',s,device)
        a=get_aux('recovery_seed'+str(s),device)
        candidates={'scale':m,'independent':a}
        if s==7:
            candidates['plain']=get_aux('control_seed7',device)
        b=forward(m,small[cal],device,True)>.5
        th={}
        for tag,net in candidates.items():
            q=forward(net,big[cal],device,tag=='scale')
            scores=decision_score(b,q).numpy()
            th[tag]=cutoff(scores)
            bounds.append(dict(seed=s,model=tag,threshold=th[tag],cal_n=len(scores),
                               original_positive=int(b.flatten(1).any(1).sum()),new=int((scores>th[tag]).sum())))
        for name,x,y,ids,groups,_ in sets:
            if name=='Normal':
                large=big[~cal]
            else:
                assert ids==list(cache[name+'_id'])
                large=images(cache[name])
            truth=y.bool()
            base=forward(m,x,device,True)>.5
            outputs={'base':base}
            for tag,net in candidates.items():
                prob=forward(net,large,device,tag=='scale')
                outputs[tag+'_all']=prob>.5
                outputs[tag+'_empty']=base|(prob>.5)&(~base.flatten(1).any(1))[:,None,None,None]
                outputs[tag+'_rank']=combine(base,prob,th[tag])
            for policy,pred in outputs.items():
                if policy.endswith(('_rank','_empty')):
                    keep=base.flatten(1).any(1)
                    assert torch.equal(base[keep],pred[keep])
                assess(name,s,policy,ids,groups,pred,base,truth,records,summary)
            if s==7:
                md,p95,av=time_routes(m,a,x,large,th['independent'],device)
                latency.append(dict(dataset=name,seed=s,median_ms=md,p95_ms=p95,mean_ms=av))
            print(s,name,'done',flush=True)
    for file,rows in [('cases',records),('metrics',summary),('calibration',bounds),('latency',latency)]:
        write_csv(out/(file+'.csv'),rows)
if __name__=='__main__':
    main()
