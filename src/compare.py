"""Matched internal and ETIS comparison. No model tuning or training."""
import argparse, csv, json, hashlib, time
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from train import dataset, split, build
from model import dice
from prepare import DATA, OUT, ROOT
from evaluate import write_csv

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def cohorts():
    x,y,rows,_=dataset()
    idx=split(rows,'pilot')
    yield 'Kvasir',x[idx],y[idx],[rows[i]['id'] for i in idx],[rows[i]['group'] for i in idx],[rows[i]['id'] for i in idx]
    d=np.load(DATA/'etis.npz')
    manifest=read(OUT/'etis_manifest.csv')
    assert list(d['ids'])==[r['id'] for r in manifest]
    x=torch.from_numpy(d['x']).permute(0,3,1,2).float()
    y=torch.from_numpy(d['y'])[:,None].float()
    t=F.avg_pool2d(x,5,5).flatten(1).numpy()
    _,groups=connected_components(cdist(t,t,'cityblock')/t.shape[1]<8,directed=False)
    yield 'ETIS',x/127.5-1,y,list(d['ids']),groups,[r['image_sha256'] for r in manifest]

@torch.no_grad()
def score(net,x,y,ids,groups,policy,device):
    rows=[]
    for i in range(0,len(x),8):
        u=x[i:i+8].to(device)
        gt=y[i:i+8].to(device)
        r=net(u)
        base=(r['base']>0).float()
        edit=(r['proposal']>0).float()
        take=r['accepted']
        selected=torch.where(take[:,:,None,None],edit,base)
        strict=(r['gain']>policy['gain'])&(r['harm'].sigmoid()<policy['risk']) if policy else torch.zeros_like(take)
        band=(F.max_pool2d(base,7,1,3)+F.max_pool2d(-base,7,1,3))>0
        ext=(~band)&(edit!=base)
        fixed=(edit!=base)&(edit==gt)
        broken=(edit!=base)&(edit!=gt)
        stats={'accepted':take,'strict':strict,'fixed_outside':(ext&(edit==gt)).sum((2,3)),
               'fixed_add':(fixed&(base==0)).sum((2,3)),'broken_add':(broken&(base==0)).sum((2,3)),
               'fixed_remove':(fixed&(base==1)).sum((2,3)),'broken_remove':(broken&(base==1)).sum((2,3)),
               'broken_outside':(ext&(edit!=gt)).sum((2,3)),
               'empty_base':base.sum((2,3))==0,'empty_edit':edit.sum((2,3))==0,
               'area':gt.mean((2,3)), 'failure_score':r['failure']}
        for k,pred in [('base',base),('always',edit),('learned',selected)]:
            stats[k]=dice(pred,gt)
            stats[k+'_fp']=((1-gt)*pred).sum((2,3))
            stats[k+'_tp']=(gt*pred).sum((2,3))
            stats[k+'_gt']=gt.sum((2,3))
            stats[k+'_negative']=(1-gt).sum((2,3))
            def contour(a):
                return (a+F.max_pool2d(-a,3,1,1))>0
            def hits(a,b):
                return (a & (F.max_pool2d(b.float(),5,1,2)>0)).sum((2,3))
            cp,cg=contour(pred),contour(gt)
            stats[k+'_boundary']=(hits(cp,cg)+hits(cg,cp))/(cp.sum((2,3))+cg.sum((2,3))).clamp_min(1)
            stats[k+'_iou']=(pred*gt).sum((2,3))/(pred+gt-pred*gt).sum((2,3)).clamp_min(1)
        vals=torch.cat([v.float() for v in stats.values()],1).cpu().numpy()
        for j,v in enumerate(vals):
            rows.append(dict(id=ids[i+j],group=groups[i+j],**dict(zip(stats,map(float,v)))))
    return rows

def aggregate(cohort,runs,groups,unique):
    _,ii=np.unique(groups,return_inverse=True)
    _,ui,counts=np.unique(unique,return_inverse=True,return_counts=True)
    n=ii.max()+1
    rng=np.random.default_rng(2026)
    w=rng.multinomial(n,np.ones(n)/n,size=3000)[:,ii]
    w=w/w.sum(1,keepdims=True)
    rows=[]
    for name,rr in runs.items():
        for rule in ['base','always','learned']:
            def col(k):
                return np.array([r[k] for r in rr])
            val=col(rule)
            ref=np.array([r[rule] for r in runs['v1']])
            diff=val-ref
            low,high=np.quantile(w@diff,[.025,.975])
            prev='v2' if name=='v2kd' else 'v1'
            step=val-np.array([r[rule] for r in runs[prev]])
            l2,h2=np.quantile(w@step,[.025,.975])
            small=col('area')<.05
            rows.append(dict(dataset=cohort,model=name,policy=rule,n=len(val),groups=n,
                unique_images=len(counts),dice=val.mean(),iou=col(rule+'_iou').mean(),
                equal_image_dice=np.average(val,weights=1/counts[ui]),
                delta_vs_v1=diff.mean(),ci_low=low,ci_high=high,
                boundary_dice_2px=col(rule+'_boundary').mean(),
                previous=prev,increment=step.mean(),increment_low=l2,increment_high=h2,
                small_n=int(small.sum()),small_dice=val[small].mean() if small.any() else '',
                harmful=int((val-col('base')<-.02).sum()),
                helpful=int((val-col('base')>.02).sum()),
                edits=int(col('accepted').sum()) if rule=='learned' else (len(val) if rule=='always' else 0),
                fixed_outside=int(col('fixed_outside').sum()) if rule=='always' else '',
                **{k:int(col(k).sum()) if rule=='always' else '' for k in
                   ('fixed_add','fixed_remove','broken_add','broken_remove')},
                broken_outside=int(col('broken_outside').sum()) if rule=='always' else ''))
    return rows

@torch.no_grad()
def benchmark(net,device,tag,**forward_options):
    u=torch.randn(1,3,160,160,device=device)
    def sync():
        if device=='cuda':
            torch.cuda.synchronize()
    times=[]
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for _ in range(60):
        sync()
        start=time.perf_counter()
        net(u,**forward_options)
        sync()
        times.append((time.perf_counter()-start)*1000)
    return dict(model=tag,parameters=sum(p.numel() for p in net.parameters()),
                device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
                median_ms=np.median(times[10:]),p95_ms=np.percentile(times[10:],95),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else '')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--skip-kd',action='store_true')
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    device='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    suffix='_cpu' if a.cpu else ''
    variants=['v1','v2']+([] if a.skip_kd else ['v2kd'])
    tables=[]
    benchmarks=[]
    dest=OUT/('comparison_seed'+str(a.seed))
    dest.mkdir(exist_ok=True)
    for cohort,x,y,ids,groups,unique in cohorts():
        runs={}
        for v in variants:
            name=('' if v=='v1' else v+'_')+f'seed{a.seed}'
            path=ROOT/'weights'/name/'complete.pt'
            info=json.loads((OUT/name/'policy.json').read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==info['checkpoint_sha256']
            net=build(v)
            net.load_state_dict(torch.load(path,map_location='cpu'))
            net.to(device).eval()
            runs[v]=score(net,x,y,ids,groups,info['selected'],device)
            if cohort=='Kvasir':
                saved=read(OUT/name/'cases.csv')
                assert ids==[r['id'] for r in saved]
                if not a.cpu:
                    assert np.allclose([r['base'] for r in runs[v]],[float(r['base']) for r in saved],atol=.0001)
                benchmarks.append(benchmark(net,device,v))
            write_csv(dest/f'{v}_{cohort}{suffix}.csv',runs[v])
            del net
        tables.extend(aggregate(cohort,runs,groups,unique))
    write_csv(dest/f'comparison{suffix}.csv',tables)
    write_csv(dest/f'benchmark{suffix}.csv',benchmarks)
    for r in tables:
        print(r['dataset'],r['model'],r['policy'],round(r['dice'],4),r['harmful'])
if __name__=='__main__':
    main()
