"""Multiscale, directed mask correction with an unrestricted recovery path."""
import torch
from torch import nn
import torch.nn.functional as F
from model import SelectiveRefiner, block, resize, mean, segmentation_loss


class RefinerV2(SelectiveRefiner):
    def __init__(self, channels=3):
        super().__init__(channels)
        del self.edit
        # Keep all four input phases rather than downsampling the detail skip.
        self.detail = nn.Sequential(nn.PixelUnshuffle(2), block(4*channels,16))
        self.context_skip = nn.Conv2d(48,16,1)
        self.fuse = nn.Sequential(nn.Conv2d(24+16+16+2,48,3,padding=1,bias=False),
                                  nn.BatchNorm2d(48),nn.SiLU(),block(48,32))
        # Each phase gets an add logit, remove logit and three spatial scale weights.
        self.actions = nn.Sequential(nn.Conv2d(32,20,1),nn.PixelShuffle(2))

    @staticmethod
    def correct(base, actions):
        add,remove = actions[:,:2].split(1,1)
        hard = (base>0).float()
        def band(radius):
            def pool(x):
                return F.max_pool2d(x,2*radius+1,1,radius)
            return (pool(hard)+pool(-hard)>0).float()
        narrow,wide = band(3),band(6)
        local,regional,global_w = actions[:,2:].softmax(1).chunk(3,1)
        alpha = local*narrow + regional*wide + global_w
        # On background, add estimates P(foreground). On foreground, remove
        # estimates P(background). A global weight permits disconnected repairs.
        candidate = torch.where(hard.bool(),-remove,add)
        proposal = base + alpha*(candidate-base)
        return dict(proposal=proposal,add=add,remove=remove,alpha=alpha,
                    narrow=narrow,wide=wide,candidate=candidate)

    def forward(self,x,threshold=0.,risk_limit=.5):
        feats=[self.stem(x)]
        for layer in self.down:
            feats.append(layer(feats[-1]))
        z=feats[-1]
        z=self.context(z.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(z)
        latent=z
        g=mean(z)
        area=self.area(g).sigmoid()
        for layer,skip in zip(self.up,reversed(feats[:-1])):
            z=layer(torch.cat([resize(z,skip),skip],1))
        heads=self.head(z)
        base,edge=resize(heads,x).chunk(2,1)
        padded=F.pad(x,(0,x.size(3)%2,0,x.size(2)%2),mode='replicate')
        fused=self.fuse(torch.cat([z,self.detail(padded),
                                   resize(self.context_skip(feats[1]),z),heads],1))
        edits=self.correct(base,self.actions(fused)[:,:,:x.size(2),:x.size(3)])
        proposal=edits['proposal']
        p,q=base.sigmoid(),proposal.sigmoid()
        stats=torch.cat([g,mean(z),area,mean(p),mean(edge.sigmoid()),
                         mean(4*p*(1-p)),mean((q-p).abs()),mean(edits['alpha'])],1)
        gain,harm,bf,ef=self.judge(stats.detach()).chunk(4,1)
        take=(gain>threshold)&(harm.sigmoid()<risk_limit)
        return dict(base=base,edge=edge,area=area,latent=latent,gain=gain,harm=harm,
                    base_failure=bf,edit_failure=ef,accepted=take,
                    logits=torch.where(take[:,:,None,None],proposal,base),
                    failure=torch.where(take,ef,bf).sigmoid(),**edits)


def loss_v2(r,y):
    hard=(r['base']>0).float()
    # Supervise each action only on the pixels where it is applicable.
    add=F.binary_cross_entropy_with_logits(r['add'],y,reduction='none')*(1-hard)
    remove=F.binary_cross_entropy_with_logits(r['remove'],1-y,reduction='none')*hard
    w=1+2*r['narrow']+r['wide']
    return segmentation_loss(r,y)+.35*((add+remove)*w).sum()/w.sum()
