"""Binary 2-D prototype. All outputs are untrained until fitted. Inputs B,C,H,W."""
import torch
from torch import nn
import torch.nn.functional as F

def block(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,i,3,stride,1,groups=i,bias=False),
                         nn.BatchNorm2d(i),nn.SiLU(),nn.Conv2d(i,o,1,bias=False),
                         nn.BatchNorm2d(o),nn.SiLU())

def resize(x,y):
    return F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False)

def mean(x):
    return x.mean((2,3))

class SelectiveRefiner(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(channels,24,3,2,1,bias=False),nn.BatchNorm2d(24),nn.SiLU(),block(24,24))
        self.down=nn.ModuleList([nn.Sequential(block(i,o,2),block(o,o)) for i,o in [(24,48),(48,96),(96,160)]])
        self.context=nn.TransformerEncoderLayer(160,4,320,dropout=0.,batch_first=True,norm_first=True)
        self.up=nn.ModuleList([block(i,o) for i,o in [(256,96),(144,48),(72,24)]])
        self.head=nn.Conv2d(24,2,1)
        self.area=nn.Linear(160,1)
        self.edit=nn.Sequential(block(26,24),nn.Conv2d(24,1,1))
        self.judge=nn.Sequential(nn.Linear(160+24+6,64),nn.SiLU(),nn.Linear(64,4))

    def forward(self,x,threshold=0.,risk_limit=0.5):
        features=[self.stem(x)]
        for layer in self.down:
            features.append(layer(features[-1]))
        z=features[-1]
        z=self.context(z.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(z)
        global_f=mean(z)
        area=self.area(global_f).sigmoid()
        for layer,skip in zip(self.up,reversed(features[:-1])):
            z=layer(torch.cat([resize(z,skip),skip],1))
        heads=self.head(z)
        base,edge=resize(heads,x).chunk(2,1)
        p=base.sigmoid()
        hard=(base>0).float()
        band=(F.max_pool2d(hard,7,1,3)+F.max_pool2d(-hard,7,1,3))>0
        delta=resize(self.edit(torch.cat([z,heads],1)),x)
        proposal=torch.where(band,base+delta,base)
        q=proposal.sigmoid()
        stats=torch.cat([global_f,mean(z),area,mean(p),mean(edge.sigmoid()),
                         mean(4*p*(1-p)),mean((q-p).abs()),mean(band.float())],1)
        # Detach to train the judge separately with the segmenter frozen.
        gain,harm,base_failure,edit_failure=self.judge(stats.detach()).chunk(4,1)
        accept=(gain>threshold)&(harm.sigmoid()<risk_limit)
        output=torch.where(accept[:,:,None,None],proposal,base)
        failure=torch.where(accept,edit_failure,base_failure).sigmoid()
        return dict(base=base,edge=edge,area=area,proposal=proposal,band=band,
                    gain=gain,harm=harm,base_failure=base_failure,edit_failure=edit_failure,
                    accepted=accept,logits=output,failure=failure)

def dice(p,y):
    return (2*mean(p*y)+1e-6)/(mean(p)+mean(y)+1e-6)

def segmentation_loss(r,y):
    y=y.float()
    edge=F.max_pool2d(y,3,1,1)+F.max_pool2d(-y,3,1,1)
    def loss(z):
        return F.binary_cross_entropy_with_logits(z,y)+1-dice(z.sigmoid(),y).mean()
    return (loss(r['base'])+loss(r['proposal']))/2 + 0.2*F.binary_cross_entropy_with_logits(r['edge'],edge)+0.1*F.l1_loss(r['area'],mean(y))

def judge_loss(r,y,margin=.02,floor=.75):
    a,b=[dice((r[k]>0).float(),y.float()) for k in ('base','proposal')]
    diff=b-a
    def classify(k,t):
        return F.binary_cross_entropy_with_logits(r[k],t.float())
    return (F.l1_loss(r['gain'],diff)+classify('harm',diff < -margin)
            +classify('base_failure',a<floor)+classify('edit_failure',b<floor))

if __name__=='__main__':
    import time, statistics
    torch.manual_seed(7)
    torch.set_num_threads(4)
    for c in (1,3):
        model=SelectiveRefiner(c)
        x=torch.randn(2,c,129,131)
        y=(torch.rand(2,1,129,131)>.7).float()
        r=model(x)
        assert r['logits'].shape==y.shape
        assert torch.equal(r['base'][~r['band']],r['proposal'][~r['band']])
        loss=segmentation_loss(r,y)+judge_loss(r,y)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            x=torch.randn(1,c,256,256)
            times=[]
            for i in range(35):
                start=time.perf_counter()
                r=model(x)
                times.append(1000*(time.perf_counter()-start))
            print(c,'channels',sum(p.numel() for p in model.parameters()),'parameters',
                  'median ms',round(statistics.median(times[5:]),2),'p95 ms',round(sorted(times[5:])[28],2))
