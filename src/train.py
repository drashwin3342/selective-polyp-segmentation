"""Fixed-schedule segmentation followed by independent decision-head fitting."""
import argparse, csv, json, random, time, hashlib
import numpy as np
import torch
from model import SelectiveRefiner, segmentation_loss, judge_loss
from prepare import DATA, ROOT, OUT, MANIFEST
from model_v2 import RefinerV2, loss_v2

def run_name(a):
    return ('' if a.variant=='v1' else a.variant+'_')+f'seed{a.seed}'

def variant_arg(p):
    p.add_argument('--variant',choices=['v1','v2','v2kd','v3'],default='v1')

def build(variant):
    if variant=='v3':
        from model_v3 import RefinerV3
        return RefinerV3()
    return SelectiveRefiner() if variant=='v1' else RefinerV2()

def dataset():
    with MANIFEST.open() as f:
        rows=list(csv.DictReader(f))
    d=np.load(DATA/'pilot.npz')
    assert list(d['ids'])==[r['id'] for r in rows]
    assert len(set(r['group'] for r in rows))==len(set((r['group'],r['split']) for r in rows))
    x=torch.from_numpy(d['x']).permute(0,3,1,2).float().div_(127.5).sub_(1)
    y=torch.from_numpy(d['y'])[:,None].float()
    return x,y,rows,str(d['sha'])

def split(rows,key):
    return [i for i,r in enumerate(rows) if r['split']==key]

def main():
    p=argparse.ArgumentParser()
    variant_arg(p)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--judge-epochs',type=int,default=60)
    a=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    x,y,rows,sha=dataset()
    name=run_name(a)
    dest=OUT/name
    weights=ROOT/'weights'/name
    dest.mkdir(parents=True,exist_ok=False)
    weights.mkdir(parents=True,exist_ok=False)
    meta=dict(vars(a),torch=str(torch.__version__),archive=sha,device=torch.cuda.get_device_name() if device=='cuda' else device,
              manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    (dest/'config.json').write_text(json.dumps(meta,indent=2))
    net=build(a.variant).to(device)
    criterion=segmentation_loss if a.variant=='v1' else loss_v2
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.0001)
    idx=split(rows,'train')
    if a.variant=='v3':
        from model_v3 import BACKBONE_SHA, augment, loss_v3
        net.initialize(DATA/'mobilenet_v2-7ebf99e0.pth')
        criterion=loss_v3
        heads=[p for k,p in net.named_parameters() if not k.startswith('encoder.')]
        opt=torch.optim.AdamW([dict(params=net.encoder.parameters(),lr=.0002),
                               dict(params=heads,lr=.002)],weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00001)
        meta.update(backbone=BACKBONE_SHA,parameters=sum(p.numel() for p in net.parameters()))
        (dest/'config.json').write_text(json.dumps(meta,indent=2))
    if a.variant=='v2kd':
        cache=np.load(DATA/'teacher.npz')
        assert np.array_equal(idx,cache['ids']) and str(cache['sha'])==sha
        assert str(cache['manifest'])==meta['manifest']
        meta.update(teacher=str(cache['teacher']),cache_seconds=float(cache['seconds']),kd_weight=.25)
        (dest/'config.json').write_text(json.dumps(meta,indent=2))
        targets=torch.from_numpy(cache['z']).float().to(device)
        projector=torch.nn.Conv2d(160,384,1).to(device)
        opt=torch.optim.AdamW([*net.parameters(),*projector.parameters()],lr=.002,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.0001)
    xt,yt=x[idx].to(device),y[idx].to(device)
    start=time.time()
    with (dest/'training.csv').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['epoch','loss','elapsed_s'])
        for epoch in range(1,a.epochs+1):
            net.train()
            total=0.
            random.shuffle(order:=list(range(len(idx))))
            for i in range(0,len(idx),a.batch):
                ids=order[i:i+a.batch]
                u,v=xt[ids],yt[ids]
                if a.variant=='v2kd':
                    teacher=targets[ids]
                for dim in (2,3):
                    if random.random()<.5:
                        u,v=u.flip(dim),v.flip(dim)
                        if a.variant=='v2kd':
                            teacher=teacher.flip(dim)
                u=(u*random.uniform(.9,1.1)+random.uniform(-.1,.1)).clamp(-1,1)
                if a.variant=='v3':
                    u,v=augment(u,v)
                opt.zero_grad(set_to_none=True)
                outputs=net(u)
                loss=criterion(outputs,v)
                if a.variant=='v2kd':
                    similarity=torch.nn.functional.cosine_similarity(projector(outputs['latent']),teacher,dim=1)
                    loss=loss+.25*(1-similarity.mean())
                loss.backward()
                opt.step()
                total+=loss.item()*len(ids)
            sched.step()
            assert np.isfinite(total)
            row=[epoch,total/len(idx),round(time.time()-start,2)]
            log.writerow(row)
            f.flush()
            print(row,flush=True)
            if epoch%5==0 or epoch==a.epochs:
                torch.save(net.state_dict(),weights/'segmenter.pt')
    del xt,yt
    net.eval()
    cache=[]
    hook=net.judge.register_forward_pre_hook(lambda module,args:cache.append(args[0]))
    j=split(rows,'judge')
    pred=[]
    with torch.no_grad():
        for k in range(0,len(j),a.batch):
            result=net(x[j[k:k+a.batch]].to(device))
            pred.append({key:result[key] for key in ('base','proposal')})
    hook.remove()
    pair={k:torch.cat([r[k] for r in pred]) for k in ('base','proposal')}
    features=torch.cat(cache)
    target=y[j].to(device)
    opt=torch.optim.AdamW(net.judge.parameters(),lr=.003)
    for _ in range(a.judge_epochs):
        opt.zero_grad(set_to_none=True)
        pair.update(zip(('gain','harm','base_failure','edit_failure'),net.judge(features).chunk(4,1)))
        loss=judge_loss(pair,target)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    torch.save(net.state_dict(),weights/'complete.pt')
    print('complete',name,'judge loss',loss.item())

if __name__=='__main__':
    main()
