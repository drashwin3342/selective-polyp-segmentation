"""Retrospective upper bounds only. Uses ground truth and cannot serve predictions."""
import csv
import numpy as np
import torch
from torch.nn import functional as F
from model import SelectiveRefiner, dice
from train import dataset, split
from evaluate import write_csv
from prepare import ROOT, OUT
import argparse

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=7)
    name=f'seed{p.parse_args().seed}'
    x,y,rows,_=dataset()
    idx=split(rows,'pilot')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=SelectiveRefiner()
    net.load_state_dict(torch.load(ROOT/'weights'/name/'complete.pt',map_location='cpu'))
    net.to(device).eval()
    with (OUT/name/'cases.csv').open() as f:
        saved=list(csv.DictReader(f))
    rec=[]
    for start in range(0,len(idx),8):
        ids=idx[start:start+8]
        pred=net(x[ids].to(device))
        gt=y[ids].to(device)
        base=(pred['base']>0).float()
        errors=base!=gt
        results={'base':dice(base,gt),'errors':errors.sum((2,3))}
        for radius in (3,6,12):
            kw=dict(kernel_size=2*radius+1,stride=1,padding=radius)
            band=F.max_pool2d(base,**kw)+F.max_pool2d(-base,**kw)>0
            if radius==3:
                assert torch.equal(band,pred['band'])
            results[f'outside_{radius}']=(errors & ~band).sum((2,3))
            results[f'perfect_{radius}']=dice(torch.where(band,gt,base),gt)
        for j,i in enumerate(ids):
            row=dict(id=rows[i]['id'],**{k:v[j].item() for k,v in results.items()})
            ref=saved[len(rec)]
            assert row['id']==ref['id'] and abs(row['base']-float(ref['base']))<1e-4
            rec.append(row)
    write_csv(OUT/name/'locality.csv',rec)
    for radius in (3,6,12):
        print(radius,sum(r[f'outside_{radius}'] for r in rec)/sum(r['errors'] for r in rec),
              np.mean([r[f'perfect_{radius}'] for r in rec]))
if __name__=='__main__':
    main()
