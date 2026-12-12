"""Exploratory operating point selected on Kvasir calibration images only."""
import numpy as np
import torch
from train import dataset,split
from compare import cohorts,write_csv
from study_v3 import archive, load_net
from prepare import OUT

# Prefer higher mean Dice among thresholds that do not increase zero-overlap count
# relative to 0.5 on calibration. Resolve ties in favor of the higher threshold.
GRID=(.05,.1,.15,.2,.25,.3,.35,.4,.45,.5)

@torch.no_grad()
def infer(net,x,device):
    return torch.cat([net(u.to(device),base_only=True).sigmoid().cpu() for u in x.split(8)]).numpy()[:,0]

def stats(prob,truth,threshold):
    mask=prob>threshold
    tp=(mask & truth).sum((1,2))
    pred=mask.sum((1,2))
    size=truth.sum((1,2))
    dice=2*tp/(pred+size)
    small=size<.05*truth.shape[1]*truth.shape[2]
    return dict(threshold=threshold,dice=dice.mean(),small_dice=dice[small].mean(),
                misses=int((tp==0).sum()),empty=int((pred==0).sum()),
                pixel_fpr=(pred-tp).sum()/(~truth).sum(),pixel_recall=tp.sum()/size.sum(),
                dice_below_half=int((dice<.5).sum()))

def main():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x,y,rows,_=dataset()
    i=split(rows,'calibration')
    sets=list(cohorts())
    if (OUT/'colon_archive.csv').exists():
        sets.append(archive())
    records,grid=[],[]
    for s in (7,17,27):
        net,_,_=load_net('v3',s,device)
        scores=infer(net,x[i],device)
        search=[dict(seed=s,**stats(scores,y[i,0].numpy().astype(bool),t)) for t in GRID]
        grid.extend(search)
        t=max((r for r in search if r['misses']<=search[-1]['misses']),
              key=lambda r:(r['dice'],r['threshold']))['threshold']
        for name,u,v,*_ in sets:
            scores=infer(net,u,device)
            for policy,cut in [('default',.5),('calibration',t)]:
                records.append(dict(dataset=name,seed=s,policy=policy,
                                    **stats(scores,v[:,0].numpy().astype(bool),cut)))
    write_csv(OUT/'v3_study'/'threshold_grid.csv',grid)
    write_csv(OUT/'v3_study'/'thresholds.csv',records)
    for r in records:
        print(r['dataset'],r['seed'],r['threshold'],round(r['dice'],4),r['misses'],round(r['pixel_fpr'],4))
if __name__=='__main__':
    main()
