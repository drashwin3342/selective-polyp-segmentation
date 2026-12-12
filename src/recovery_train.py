"""Independent high-resolution polyp localizer. Kvasir training split only."""
import argparse, csv, io, zipfile, random, time, hashlib, json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2
from PIL import Image
from model_v3 import conv, augment, BACKBONE_SHA
from model import resize, block, dice
from prepare import DATA, MANIFEST, ROOT, OUT


class Localizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=mobilenet_v2(weights=None).features[:13]
        self.point=nn.Sequential(conv(96,32),nn.Conv2d(32,1,1))
        self.merge=nn.Sequential(conv(96+32+1,48,3),block(48,32))
        self.mask=nn.Sequential(conv(32+24,32,3),block(32,24),nn.Conv2d(24,1,1))
        self.register_buffer('mu',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('sd',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        z=((x+1)/2-self.mu)/self.sd
        for i,l in enumerate(self.encoder):
            z=l(z)
            if i==3: fine=z
            if i==6: mid=z
        loc=self.point(z)
        fused=self.merge(torch.cat([resize(z,mid),mid,resize(loc.sigmoid(),mid)],1))
        m=self.mask(torch.cat([resize(fused,fine),fine],1))
        return resize(m,x),loc

    def init_pretrained(self):
        file=DATA/'mobilenet_v2-7ebf99e0.pth'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==BACKBONE_SHA
        source=mobilenet_v2(weights=None)
        source.load_state_dict(torch.load(file,map_location='cpu'))
        self.encoder.load_state_dict(source.features[:13].state_dict())


def prepare():
    with MANIFEST.open() as f:
        ids=[r['id'] for r in csv.DictReader(f) if r['split']=='train']
    d=DATA/'recovery_train.npz'
    if not d.exists():
        x,y=[],[]
        with zipfile.ZipFile(DATA/'kvasir-seg.zip') as z:
            for key in ids:
                def get(folder):
                    return Image.open(io.BytesIO(z.read('Kvasir-SEG/'+folder+'/'+key+'.jpg')))
                x.append(np.array(get('images').convert('RGB').resize((256,256),Image.Resampling.BILINEAR)))
                y.append(np.asarray(get('masks').convert('L').resize((256,256),Image.Resampling.NEAREST))>=128)
        np.savez(d,x=x,y=y,ids=ids)
    arr=np.load(d)
    assert list(arr['ids'])==ids and len(ids)==584
    return torch.from_numpy(arr['x']).permute(0,3,1,2),torch.from_numpy(arr['y'])[:,None]


def objective(logit,loc,y,plain=False):
    bce=F.binary_cross_entropy_with_logits(logit,y,reduction='none')
    loss=1-dice(logit.sigmoid(),y).mean()+bce.mean()
    hit=F.adaptive_max_pool2d(y,loc.shape[-2:])
    loss=loss+.25*F.binary_cross_entropy_with_logits(loc,hit)
    if not plain:
        hard=(bce*(1-y)).flatten(1).topk(y.shape[-1]**2//20,dim=1).values.mean()
        loss=loss+.08*hard
    return loss


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--plain',action='store_true')
    a=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.backends.cudnn.deterministic=True
    x,y=prepare()
    tag=('control' if a.plain else 'recovery')+f'_seed{a.seed}'
    out=OUT/tag
    weights=ROOT/'weights'/tag
    out.mkdir(exist_ok=False)
    weights.mkdir(exist_ok=False)
    model=Localizer()
    model.init_pretrained()
    model.to(device)
    head=[p for k,p in model.named_parameters() if not k.startswith('encoder.')]
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=.00025),
                           dict(params=head,lr=.002)],weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.00001)
    meta=dict(seed=a.seed,plain=a.plain,epochs=20,batch=12,
              params=sum(p.numel() for p in model.parameters()),
              manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    (out/'config.json').write_text(json.dumps(meta,indent=2))
    start=time.time()
    with (out/'training.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['epoch','loss','elapsed'])
        for epoch in range(1,21):
            total=0
            order=torch.randperm(len(x))
            for step,idx in enumerate(order.split(12)):
                u=x[idx].to(device).float()/127.5-1
                v=y[idx].to(device).float()
                for dim in [2,3]:
                    if random.random()<.5:
                        u,v=u.flip(dim),v.flip(dim)
                u,v=augment(u,v)
                opt.zero_grad(set_to_none=True)
                logit,loc=model(u)
                loss=objective(logit,loc,v,a.plain)
                if step%2==0:
                    # Channelwise contrast/offset, preserving spatial alignment.
                    style=(u*(.7+.6*torch.rand(len(u),3,1,1,device=device))+
                           .36*torch.rand(len(u),3,1,1,device=device)-.18).clamp(-1,1)
                    if not a.plain:
                        other,_=model(F.interpolate(style,160,mode='bilinear',align_corners=False))
                        loss=loss+.2*(resize(other,u).sigmoid()-logit.detach().sigmoid()).abs().mean()
                loss.backward()
                opt.step()
                total+=len(idx)*loss.item()
            schedule.step()
            assert np.isfinite(total)
            row=[epoch,total/len(x),round(time.time()-start,2)]
            w.writerow(row)
            f.flush()
            print(tag,*row)
    torch.save(model.state_dict(),weights/'localizer.pt')

if __name__=='__main__':
    main()
