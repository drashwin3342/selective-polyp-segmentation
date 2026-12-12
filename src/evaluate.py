"""Evaluate frozen weights. The pilot split never determines decision thresholds."""
import argparse, csv, hashlib, json
import numpy as np
import torch
from scipy.stats import beta
from model import SelectiveRefiner, dice
from train import dataset, split, build, variant_arg, run_name
from prepare import ROOT, OUT, MANIFEST

GRID=[(gain,risk) for gain in (-.01,-.005,0.,.005,.01) for risk in (.2,.5)]

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def upper(k,n):
    if not n or k==n:
        return 1.
    return float(beta.ppf(1-.05/len(GRID),k+1,n-k))

def select(r,g,risk):
    return (r['gain']>g)&(r['harm']<risk)

def calibrate(r,groups):
    # One outcome per group. An accepted group is harmed if any accepted edit harms it.
    policies=[]
    diff=r['proposal']-r['base']
    for g,h in GRID:
        take=select(r,g,h)
        n=len(set(groups[take]))
        k=len(set(groups[take & (diff<-.02)]))
        policies.append(dict(gain=g,risk=h,accepted_groups=n,harmed_groups=k,
                             upper_bound=upper(k,n),mean_gain=float(np.mean(diff*take))))
    ok=[p for p in policies if p['upper_bound']<=.05 and p['mean_gain']>0]
    return policies,max(ok,key=lambda p:p['mean_gain'],default=None)

@torch.no_grad()
def infer(net,x,y,idx,device):
    all_rows=[]
    for i in range(0,len(idx),8):
        b=idx[i:i+8]
        r=net(x[b].to(device))
        gt=y[b].to(device)
        scores={k:dice((r[k]>0).float(),gt) for k in ('base','proposal')}
        scores['gain']=r['gain']
        for k in ('harm','base_failure','edit_failure'):
            scores[k]=r[k].sigmoid()
        p=r['base'].sigmoid().clamp(1e-6,1-1e-6)
        scores['entropy']=(-(p*p.log()+(1-p)*(1-p).log())).mean((2,3))
        all_rows.append({k:v.flatten().cpu().numpy().astype(float) for k,v in scores.items()})
    return {k:np.concatenate([row[k] for row in all_rows]) for k in all_rows[0]}

def summarize(r,policies,groups):
    base=r['base']
    delta=r['proposal']-base
    rng=np.random.default_rng(2026)
    keys,inverse=np.unique(groups,return_inverse=True)
    weights=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=3000)[:,inverse]
    metrics=[]
    for name,take in policies.items():
        values=base+take*delta
        failure=values<.75
        risk=np.where(take,r['edit_failure'],r['base_failure'])
        rank=np.argsort(-risk)
        budget=int(np.ceil(.1*len(base)))
        k=int((take & (delta<-.02)).sum())
        ci=np.quantile((weights@(values-base))/weights.sum(1),[.025,.975])
        metrics.append(dict(policy=name,dice=values.mean(),delta_vs_base=(values-base).mean(),
                     ci_low=ci[0],ci_high=ci[1],edits=int(take.sum()),harm_count=k,
                     harm_per_edit=k/int(take.sum()) if take.any() else '',
                     failures=int(failure.sum()),flagged_failures=int(failure[rank[:budget]].sum()),
                     review_slots=budget,brier=np.mean((risk-failure)**2)))
    return metrics

def main():
    p=argparse.ArgumentParser()
    variant_arg(p)
    p.add_argument('--seed',type=int,default=7)
    a=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    x,y,rows,sha=dataset()
    dest=OUT/run_name(a)
    meta=json.loads((dest/'config.json').read_text())
    assert meta['archive']==sha and meta['manifest']==hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    weights=ROOT/'weights'/dest.name/'complete.pt'
    net=build(a.variant)
    # Only load locally produced, trusted checkpoints.
    net.load_state_dict(torch.load(weights,map_location='cpu'))
    net.to(device).eval()
    def run(key):
        idx=split(rows,key)
        return infer(net,x,y,idx,device),np.array([rows[i]['group'] for i in idx]),idx
    c,groups,_=run('calibration')
    grid,best=calibrate(c,groups)
    write_csv(dest/'calibration.csv',grid)
    (dest/'policy.json').write_text(json.dumps(dict(selected=best,fallback='base',
          checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest()),indent=2))
    r,groups,idx=run('pilot')
    default=select(r,0,.5)
    entropy=np.zeros(len(idx),bool)
    entropy[np.argsort(-r['entropy'])[:default.sum()]]=True
    policies=dict(base=np.zeros(len(idx),bool),always=np.ones(len(idx),bool),
                  learned=default,entropy_matched=entropy,
                  calibrated=select(r,best['gain'],best['risk']) if best else np.zeros(len(idx),bool),
                  oracle=r['proposal']>r['base'])
    metrics=summarize(r,policies,groups)
    write_csv(dest/'metrics.csv',metrics)
    write_csv(dest/'cases.csv',[dict(id=rows[i]['id'],group=rows[i]['group'],
               **{k:v[j] for k,v in r.items()},**{'use_'+k:int(v[j]) for k,v in policies.items()})
               for j,i in enumerate(idx)])
    for m in metrics:
        print(m['policy'],round(m['dice'],5),m['edits'],m['harm_count'])
    print('selected',best)

if __name__=='__main__':
    main()
