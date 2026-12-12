"""Macros over training seeds and paired bootstrap over fixed image groups."""
import numpy as np
from compare import read,write_csv
from prepare import OUT
from scipy.stats import beta

dest=OUT/'recovery'

def run():
    metrics=read(dest/'metrics.csv')
    cases=read(dest/'cases.csv')
    summary=[]
    ci=[]
    for d in ('Kvasir','ETIS','ColonDB_archive','Normal'):
        m=[r for r in metrics if r['dataset']==d]
        for p in sorted(set(r['policy'] for r in m)):
            rows=[r for r in m if r['policy']==p]
            out=dict(dataset=d,policy=p,seeds=len(rows))
            for k in ['dice','small','fpr','base_empty','inserted','any_recovery','dice50','false_insertions','zero','nonempty']:
                if not rows[0][k]:
                    continue
                vals=[float(r[k]) for r in rows]
                out[k]=np.mean(vals)
                if k=='dice':
                    out['sd']=np.std(vals,ddof=1) if len(vals)>1 else ''
            summary.append(out)
        if d=='Normal':
            continue
        c=[r for r in cases if r['dataset']==d]
        def series(p):
            rr=sorted((r for r in c if r['policy']==p),key=lambda r:(r['seed'],r['id']))
            assert len(rr)%3==0
            keys=np.array([(r['id'],r['group']) for r in rr]).reshape(3,-1,2)
            assert (keys==keys[0]).all()
            return np.array([float(r['dice']) for r in rr]).reshape(3,-1),keys[0]
        base,keys=series('base')
        _,idx=np.unique(keys[:,1],return_inverse=True)
        n=idx.max()+1
        w=np.random.default_rng(2026).multinomial(n,np.ones(n)/n,size=5000)[:,idx]
        w=w/w.sum(1,keepdims=True)
        for first,second in [('independent_rank','base'),('scale_rank','base'),
                             ('independent_rank','scale_rank'),('scale_all','base'),
                             ('independent_empty','base'),('scale_empty','base')]:
            a,k=series(first)
            b,l=series(second)
            assert (k==l).all()
            delta=(a-b).mean(0)
            lo,hi=np.quantile(w@delta,[.025,.975])
            ci.append(dict(dataset=d,groups=n,first=first,second=second,delta=delta.mean(),low=lo,high=hi))
    write_csv(dest/'summary.csv',[{k:r.get(k,'') for k in summary[0]} for r in summary])
    write_csv(dest/'intervals.csv',ci)
    normal=[]
    for r in metrics:
        if r['dataset']!='Normal':
            continue
        k,n=int(r['inserted']),int(r['n'])
        normal.append(dict(seed=r['seed'],policy=r['policy'],new=k,total=r['nonempty'],
                           low=beta.ppf(.025,k,n-k+1) if k else 0,
                           high=beta.ppf(.975,k+1,n-k) if k<n else 1))
    write_csv(dest/'controls.csv',normal)

if __name__=='__main__':
    run()
