"""Torchvision LR-ASPP control with the same Kvasir split and 30-epoch schedule."""
import csv,random,hashlib,time
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_large
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from train import dataset,split,ROOT,DATA,OUT
from model import dice
from model_v3 import augment

class Control(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=lraspp_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=1)
        self.register_buffer("mu",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("sd",torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x,base_only=True):
        return self.net(((x+1)/2-self.mu)/self.sd)['out']

def train(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(4)
    x,y,rows,_=dataset()
    idx=split(rows,"train")
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    x,y=x[idx].to(dev),y[idx].to(dev)
    m=Control()
    init=DATA/'mobilenet_v3_large-5c1a4163.pth'
    assert hashlib.sha256(init.read_bytes()).hexdigest()=='5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997'
    src=mobilenet_v3_large(weights=None)
    src.load_state_dict(torch.load(init,map_location='cpu'))
    m.net.backbone.load_state_dict(src.features.state_dict())
    m.to(dev).train()
    print(seed,dev,len(x),sum(p.numel() for p in m.parameters()))
    opt=torch.optim.AdamW([dict(params=m.net.backbone.parameters(),lr=.0002),
                           dict(params=m.net.classifier.parameters(),lr=.002)],weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.00001)
    key=f'lraspp_seed{seed}'
    dest=ROOT/'weights'/key
    dest.mkdir(exist_ok=False)
    (OUT/key).mkdir(exist_ok=False)
    start=time.time()
    with (OUT/key/'training.csv').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['epoch','loss','seconds'])
        for epoch in range(30):
            ids=list(range(len(x)))
            random.shuffle(ids)
            loss_sum=0
            for i in range(0,len(ids),16):
                ix=ids[i:i+16]
                a,b=x[ix],y[ix]
                for dim in (2,3):
                    if random.random()<.5:a,b=a.flip(dim),b.flip(dim)
                a=(a*random.uniform(.9,1.1)+random.uniform(-.1,.1)).clamp(-1,1)
                a,b=augment(a,b)
                opt.zero_grad(set_to_none=True)
                z=m(a)
                loss=F.binary_cross_entropy_with_logits(z,b)+1-dice(z.sigmoid(),b).mean()
                loss.backward()
                opt.step()
                loss_sum+=float(loss)*len(ix)
            sched.step()
            trace=(epoch+1,loss_sum/len(x),round(time.time()-start,1))
            log.writerow(trace)
            f.flush()
            print(seed,*trace)
    torch.save(m.state_dict(),dest/'control.pt')
if __name__=='__main__':
    for seed in (7,17,27):train(seed)
