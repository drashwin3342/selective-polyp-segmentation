"""Report V3 repetitions separately from single-seed reference runs."""
import argparse
import hashlib
import json

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from compare import benchmark, cohorts, read, score, write_csv
from model import dice
from prepare import ROOT, OUT, DATA, MANIFEST
from train import build


def archive():
    d=np.load(DATA/'colon_archive.npz')
    ids=list(d['ids'])
    ref={row['id']:row for row in read(OUT/'colon_archive.csv')}
    x=torch.from_numpy(d['x']).permute(0,3,1,2).float()
    t=torch.nn.functional.avg_pool2d(x,5,5).flatten(1).numpy()
    _,groups=connected_components(cdist(t,t,'cityblock')/t.shape[1]<8,directed=False)
    return ('ColonDB_archive',x/127.5-1,torch.from_numpy(d['y'])[:,None].float(),ids,groups,
            [ref[key]['image_sha256'] for key in ids])


def load_net(v,seed,device):
    run=('' if v=='v1' else v+'_')+f'seed{seed}'
    meta=json.loads((OUT/run/'config.json').read_text())
    policy=json.loads((OUT/run/'policy.json').read_text())
    assert meta['manifest']==hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    path=ROOT/'weights'/run/'complete.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==policy['checkpoint_sha256']
    net=build(v)
    net.load_state_dict(torch.load(path,map_location='cpu'))
    return net.to(device).eval(),policy['selected'],run


@torch.no_grad()
def probe(net,rows,x,y,device):
    # Inference interventions on unchanged weights. These are not retrained ablations.
    for start in range(0,len(x),8):
        u=x[start:start+8].to(device)
        gt=y[start:start+8].to(device)
        for key,kw in [('no_locator',dict(hide_locator=True)),('blank_hint',dict(blank_hint=True))]:
            out=net(u,**kw)
            values=dice((out['proposal']>0).float(),gt).flatten().tolist()
            for j,val in enumerate(values):
                rows[start+j][key]=val


def summarize(name,variant,seed,rows,unique):
    def col(key):
        return np.array([r[key] for r in rows])
    base=col('base')
    small=col('area')<.05
    zero=col('base_tp')==0
    empty=col('empty_base')>0
    _,ui,counts=np.unique(unique,return_inverse=True,return_counts=True)
    for p in ('base','always','learned'):
        v=col(p)
        tp=col(p+'_tp')
        fp=col(p+'_fp')
        yield dict(dataset=name,model=variant,seed=seed,policy=p,n=len(rows),
                   groups=len(set(col('group'))),unique=len(counts),
                   dice=v.mean(),unique_dice=np.average(v,weights=1/counts[ui]),
                   iou=col(p+'_iou').mean(),boundary=col(p+'_boundary').mean(),
                   small_n=int(small.sum()),small_dice=v[small].mean(),
                   small_zero_overlap=int((small & (tp==0)).sum()),
                   zero_overlap=int((tp==0).sum()),empty=int(((fp+tp)==0).sum()),
                   pixel_fpr=fp.sum()/col(p+'_negative').sum(),
                   pixel_recall=tp.sum()/col(p+'_gt').sum(),
                   base_empty=int(empty.sum()),empty_to_overlap=int((empty & (tp>0)).sum()),
                   miss_to_dice50=int((zero & (v>=.50)).sum()),
                   harm=int((v-base<-.02).sum()),help=int((v-base>.02).sum()),
                   edits=int(col('accepted').sum()) if p=='learned' else (len(v) if p=='always' else 0),
                   without_locator=col('no_locator').mean() if p=='always' and variant=='v3' else '',
                   blank_hint=col('blank_hint').mean() if p=='always' and variant=='v3' else '')


def contrasts(name,runs,groups):
    # The paired comparison uses seed 7 only. Never treat seeds as independent images.
    _,ii=np.unique(groups,return_inverse=True)
    n=ii.max()+1
    weights=np.random.default_rng(2026).multinomial(n,np.ones(n)/n,size=3000)[:,ii]
    weights=weights/weights.sum(1,keepdims=True)
    def col(tag,policy):
        return np.array([r[policy] for r in runs[tag]])
    for variant in ('v1','v2','v2kd'):
        ref=('' if variant=='v1' else variant+'_')+'seed7'
        for p in ('base','always','learned'):
            diff=col('v3_seed7',p)-col(ref,p)
            low,high=np.quantile(weights@diff,[.025,.975])
            yield dict(dataset=name,policy=p,comparator=variant,seed=7,delta=diff.mean(),
                       low=low,high=high)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[7,17,27])
    parser.add_argument('--archive',action='store_true')
    args=parser.parse_args()
    assert 7 in args.seeds
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    torch.manual_seed(7)
    dest=OUT/'v3_study'
    dest.mkdir(exist_ok=True)
    tables,paired,timing=[],[],[]
    models=[('v1',7),('v2',7),('v2kd',7)]+[('v3',s) for s in args.seeds]
    sets=list(cohorts())
    if args.archive:
        sets.append(archive())
    for name,x,y,ids,groups,unique in sets:
        runs={}
        for v,s in models:
            net,policy,tag=load_net(v,s,device)
            rows=score(net,x,y,ids,groups,policy,device)
            if name=='Kvasir':
                saved=read(OUT/tag/'cases.csv')
                assert ids==[r['id'] for r in saved]
                assert np.allclose([r['base'] for r in rows],[float(r['base']) for r in saved],atol=.0001)
                timing.append(benchmark(net,device,tag))
                if v=='v3':
                    probe_x=x[:2].to(device)
                    with torch.no_grad():
                        assert torch.allclose(net(probe_x,base_only=True),net(probe_x)['base'])
                    del probe_x
                    timing.append(benchmark(net,device,tag+'_base_only',base_only=True))
            if v=='v3':
                probe(net,rows,x,y,device)
            del net
            runs[tag]=rows
            write_csv(dest/f'{name}_{tag}.csv',rows)
            tables.extend(summarize(name,v,s,rows,unique))
            print(name,tag,'base / edit / gate',*[round(r['dice'],4) for r in tables[-3:]])
        paired.extend(contrasts(name,runs,groups))
    write_csv(dest/'metrics.csv',tables)
    write_csv(dest/'paired_seed7.csv',paired)
    write_csv(dest/'benchmark.csv',timing)
    avg=[]
    for name,*_ in sets:
        for p in ('base','always','learned'):
            items=[r for r in tables if r['model']=='v3' and r['dataset']==name and r['policy']==p]
            row=dict(dataset=name,policy=p,seeds=len(items))
            for k in ('dice','iou','small_dice','boundary','pixel_fpr','pixel_recall','zero_overlap','unique_dice'):
                values=[r[k] for r in items]
                row[k]=np.mean(values)
                row[k+'_sd']=np.std(values,ddof=1) if len(items)>1 else ''
            avg.append(row)
    write_csv(dest/'v3_summary.csv',avg)

if __name__=='__main__':
    main()
