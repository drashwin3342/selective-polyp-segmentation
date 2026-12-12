"""Expected value of random retries at exactly the observed aggregate budget."""
import numpy as np
from transfer import D,MODELS,SEEDS,write_csv
from transfer_summary import read,collect,ci
def matched(x,t,floor=-2):
    a,b=x['lo'],x['hi']
    pos=x['truth']>0
    first=a>t
    ready=~first
    gated=ready&(a>floor)
    q=gated.sum()/ready.sum()
    d=[2*x['tp'+i]/np.maximum(x['area'+i]+x['truth'],1) for i in ('1','2')]
    added=ready&(b>t)
    gain=added*d[1]
    benefit=(gated-q)*gain
    flags=(gated-q)*added
    cost=gated.astype(float)-q*ready
    assert np.isclose(cost.sum(),0)
    return dict(chance=q,retry=int(gated.sum()),eligible=int(ready.sum()),first=(first*d[0])[pos].mean(),
       random_dice=(first*d[0]+q*gain)[pos].mean(),random_alarm=(first+q*added)[~pos].mean(),
       gained=int(((gain>0)&gated).sum()),lost=int(((gain>0)&~gated).sum()),lost_cases=int((added&~gated&pos).sum()),
       alerts_removed=int((added&~gated&~pos).sum())),benefit,flags

def main():
    rows=[];intervals=[]
    for net in MODELS:
        ds=[];alarms=[]
        for s in SEEDS:
            x=collect('PolypGen',net,s)
            ok=(x['truth']>0)|np.char.startswith(x['id'],'negative_')
            x={k:v[ok] for k,v in x.items()}
            param=next(r for r in read('thresholds') if r['model']==net and r['seed']==str(s))
            assert param['full']==param['gated']
            a,d,f=matched(x,float(param['full']))
            rows.append(dict(model=net,seed=s,**a))
            ds.append(d);alarms.append(f)
        for metric,data,idx in [('dice',ds,x['truth']>0),('alarm',alarms,x['truth']==0)]:
            delta=np.mean(data,axis=0)[idx]
            lo,hi=ci(delta,x['group'][idx])
            intervals.append(dict(model=net,metric=metric,delta=delta.mean(),lo=lo,hi=hi))
    write_csv(D/'budget.csv',rows)
    write_csv(D/'budget_intervals.csv',intervals)
if __name__=='__main__':main()
