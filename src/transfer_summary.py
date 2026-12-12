"""Reconstruct policies from saved counts. No neural network training here."""
import csv
import numpy as np
from transfer import D,SEEDS,SETS,MODELS,threshold,joint,policy
from evaluate import write_csv

def read(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def arr(rows,k,kind=float):
    return np.array([r[k] for r in rows],dtype=kind)
def collect(dataset,model,seed):
    r=read(f'{dataset}_{model}_{seed}')
    return {k:arr(r,k,str if k in ('id','group') else float) for k in r[0]}
def ci(delta,group):
    groups,g=np.unique(group,return_inverse=True)
    n=len(groups)
    counts=np.random.default_rng(2026).multinomial(n,np.full(n,1/n),size=5000)
    ratio=(counts@np.bincount(g,weights=delta))/(counts@np.bincount(g))
    return np.quantile(ratio,[.025,.975])
def run():
    totals=[];params=[];comparisons=[];bygroup=[];perseed=[];leave=[];conflict=[]
    for ds in SETS:
        results={}
        manifest={r['id']:r['image_sha256'] for r in read(ds)}
        for model in MODELS:
            c1,c2=arr(read(model+'_cost'),'mac')/1e6
            store={}
            for seed in SEEDS:
                cal=collect('Cecum',model,seed)
                x=collect(ds,model,seed)
                ok=(x['truth']>0)|np.char.startswith(x['id'],'negative_')
                uncertain={k:v[~ok] for k,v in x.items()}
                x={k:v[ok] for k,v in x.items()}
                pos=x['truth']>0
                neg=~pos
                group=x['group']
                ids=x['id']
                hashes=[manifest[i] for i in ids]
                _,inv,cnt=np.unique(hashes,return_inverse=True,return_counts=True)
                a,b=x['lo'],x['hi']
                sel=cal['group']=='cal'
                u,v=cal['lo'][sel],cal['hi'][sel]
                assert len(u)==50
                p,q=x['pklo'],x['pkhi']
                tp=max(.5,threshold(np.maximum(cal['pklo'][sel],cal['pkhi'][sel])))
                tl,th,t=map(threshold,(u,v,joint(u,v)))
                cf={l:threshold(joint(u,v,l)) for l in (-4,-2,0)}
                if ds==SETS[0]:params.append(dict(model=model,seed=seed,low=tl,high=th,full=t,gated=cf[-2],minus4=cf[-4],zero=cf[0],peak=tp))
                off=np.zeros(len(a),bool)
                variants={'raw160':(np.ones(len(a),int),off),'raw256':(np.full(len(a),2),off),
                          'low':((a>tl).astype(int),off),'high':(2*(b>th),off),
                          'full':policy(a,b,t),'gated':policy(a,b,cf[-2],-2),'fixed':policy(a,b,t,-2),
                          'minus4':policy(a,b,cf[-4],-4),'zero':policy(a,b,cf[0],0),
                          'peak':policy(p,q,tp)}
                if ds=='PolypGen':
                    assert len(uncertain['lo'])==126 and pos.sum()==627 and neg.sum()==855
                    for tag,floor,thresh in [('gated',-2,cf[-2]),('full',-np.inf,t),('high',None,th)]:
                        ua,ub=uncertain['lo'],uncertain['hi']
                        flag=ub>thresh if floor is None else joint(ua,ub,floor)>thresh
                        clean=(variants[tag][0][neg]>0).sum()
                        conflict.append(dict(model=model,seed=seed,policy=tag,ambiguous=flag.mean(),confirmed=clean/855,all_empty=(flag.sum()+clean)/981))
                    folds=np.unique(group[neg])
                    for tag,floor in [('loo',-2),('looFull',-np.inf),('looHigh',None)]:
                        sub=np.zeros(len(a),int);go=off.copy()
                        for name in np.unique(group):
                            idx=group==name
                            train=neg&~idx
                            if floor is None:
                                cutoff=threshold(b[train]);sub[idx]=2*(b[idx]>cutoff)
                            else:
                                cutoff=threshold(joint(a[train],b[train],floor))
                                sub[idx],go[idx]=policy(a[idx],b[idx],cutoff,floor)
                            leave.append(dict(model=model,seed=seed,policy=tag,group=name,n=int(train.sum()),threshold=cutoff))
                        variants[tag]=(sub,go)
                for tag,(choice,go) in variants.items():
                    area=np.choose(choice,[np.zeros(len(a)),x['area1'],x['area2']])
                    hits=np.choose(choice,[np.zeros(len(a)),x['tp1'],x['tp2']])
                    dice=2*hits/np.maximum(1,area+x['truth'])
                    cost=np.full(len(a),c2) if tag in ('raw256','high','looHigh') else c1+go*c2
                    mat=np.stack([dice,(area>0),go,cost,dice/(2-dice),dice>=.5],1)
                    store.setdefault(tag,[]).append(mat)
                    perseed.append(dict(dataset=ds,model=model,policy=tag,seed=seed,dice=dice[pos].mean(),alarms=int((area[neg]>0).sum()),retry=go.mean()))
            for tag,mats in store.items():
                m=np.mean(mats,0)
                results[model+'_'+tag]=m
                def stats(idx):
                    i=idx&pos;j=idx&neg
                    return dict(positives=int(i.sum()),negatives=int(j.sum()),dice=m[i,0].mean() if i.any() else '',
                                alarm=m[j,1].mean() if j.any() else '',retry=m[idx,2].mean(),mac=m[idx,3].mean(),
                                iou=m[i,4].mean() if i.any() else '',hit50=m[i,5].mean() if i.any() else '')
                totals.append(dict(dataset=ds,model=model,policy=tag,**stats(pos|neg),
                    unique_dice=np.average(m[pos,0],weights=1/cnt[inv[pos]]),
                    unique_alarm=np.average(m[neg,1],weights=1/cnt[inv[neg]]) if neg.any() else '',
                    retry_neg=m[neg,2].mean() if neg.any() else '',retry_pos=m[pos,2].mean(),
                    small_dice=m[pos&(x['truth']<1280),0].mean() if (pos&(x['truth']<1280)).any() else ''))
                if ds=='PolypGen':
                    for name in np.unique(group):
                        bygroup.append(dict(model=model,policy=tag,group=name,**stats(group==name)))
        if ds=='PolypGen':
            for ctrl in ('v3_full','v3_high','v3_low','v3_fixed','lraspp_gated','lraspp_high','v3_peak','v3_raw256'):
                delta=results['v3_gated']-results[ctrl]
                for k,idx in enumerate([pos,neg,pos|neg,pos|neg]):
                    d=delta[idx,k]
                    lo,hi=ci(d,group[idx])
                    comparisons.append(dict(compared_to=ctrl,metric=('dice','alarm','retry','mac')[k],delta=d.mean(),lo=lo,hi=hi))
    for name,rows in [('summary',totals),('groups',bygroup),('intervals',comparisons),('thresholds',params),('byseed',perseed),('leaveout',leave),('conflicts',conflict)]:
        write_csv(D/(name+'.csv'),rows)
if __name__=='__main__':run()
