"""Lightweight shared encoder with a coarse locator and a full-field second mask."""
from hashlib import sha256

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2

from model import block, resize, mean, dice

BACKBONE_SHA = '7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f'


def conv(i, o, k=1):
    return nn.Sequential(nn.Conv2d(i,o,k,padding=k//2,bias=False),
                         nn.BatchNorm2d(o),nn.SiLU())


class RefinerV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mobilenet_v2(weights=None).features[:17]
        self.register_buffer('mu', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('sigma', torch.tensor([.229,.224,.225])[None,:,None,None])
        self.project = nn.ModuleList(conv(i,48) for i in (32,96,160))
        self.coarse = nn.Sequential(conv(144,80,3),block(80,64))
        # Locator reads only the encoder pyramid, independent of the mask logits.
        self.locator = nn.Sequential(conv(144,32),block(32,32),nn.Conv2d(32,1,1))
        self.quarter = nn.Sequential(conv(64+24,48,3),block(48,48))
        self.half_res = nn.Sequential(conv(48+16,32),block(32,32))
        self.base_head = nn.Conv2d(32,1,1)
        self.repair = nn.Sequential(conv(32+2+3,32,3),block(32,24),nn.Conv2d(24,4,1),
                                    nn.PixelShuffle(2))
        self.judge = nn.Sequential(nn.Linear(64+8,48),nn.SiLU(),nn.Linear(48,4))

    def initialize(self,path):
        if sha256(path.read_bytes()).hexdigest()!=BACKBONE_SHA:
            raise ValueError('Expected official MobileNetV2 V2 ImageNet checkpoint')
        full=mobilenet_v2(weights=None)
        full.load_state_dict(torch.load(path,map_location='cpu'))
        self.encoder.load_state_dict(full.features[:17].state_dict())

    def forward(self,x,threshold=0.,risk_limit=.5,blank_hint=False,hide_locator=False,base_only=False):
        z=((x+1)/2-self.mu)/self.sigma
        taps=[]
        for i,layer in enumerate(self.encoder):
            z=layer(z)
            if i in (1,3,6,13,16):
                taps.append(z)
        pyramid=torch.cat([resize(proj(f),taps[2]) for f,proj in zip(taps[2:],self.project)],1)
        if not base_only:
            loc=self.locator(pyramid)
        coarse=self.coarse(pyramid)
        quarter=self.quarter(torch.cat([resize(coarse,taps[1]),taps[1]],1))
        fine=self.half_res(torch.cat([resize(quarter,taps[0]),taps[0]],1))
        base_low=self.base_head(fine)
        base=resize(base_low,x)
        if base_only:
            return base
        hint=base_low.detach().sigmoid()
        if self.training:
            hint=hint*(torch.rand((len(x),1,1,1),device=x.device)>.25)
        if blank_hint:
            hint=torch.zeros_like(hint)
        guide=resize(loc,fine).sigmoid()
        if hide_locator:
            guide=torch.zeros_like(guide)
        features=torch.cat([fine,hint,guide,resize(x,fine)],1)
        proposal=self.repair(features)[:,:,:x.shape[2],:x.shape[3]]
        p,q=base.sigmoid(),proposal.sigmoid()
        stats=torch.cat([mean(coarse),mean(p),mean(q),mean(guide),mean((p-q).abs()),
                         mean(4*p*(1-p)),mean(4*q*(1-q)),p.amax((2,3)),q.amax((2,3))],1)
        gain,harm,bf,ef=self.judge(stats.detach()).chunk(4,1)
        take=(gain>threshold)&(harm.sigmoid()<risk_limit)
        return dict(base=base,proposal=proposal,locator=loc,gain=gain,harm=harm,
                    base_failure=bf,edit_failure=ef,accepted=take,
                    logits=torch.where(take[:,:,None,None],proposal,base),
                    failure=torch.where(take,ef,bf).sigmoid())


def loss_v3(r,y):
    def seg(z,gt):
        return F.binary_cross_entropy_with_logits(z,gt)+1-dice(z.sigmoid(),gt).mean()
    # Preserve even a one-pixel target on the locator grid.
    hit=F.adaptive_max_pool2d(y,r['locator'].shape[-2:])
    return .4*seg(r['base'],y)+.6*seg(r['proposal'],y)+.25*seg(r['locator'],hit)


def augment(x,y):
    # Per-image scale, translation and rotation. Shared grid for image and mask.
    n=len(x)
    rand=lambda *shape: torch.rand(*shape,device=x.device)
    angle=(rand(n)-.5)*.75
    scale=.78+.44*rand(n)
    c,s=angle.cos()*scale,angle.sin()*scale
    dx,dy=(rand(2,n)-.5)*.24
    theta=torch.stack([c,-s,dx,s,c,dy],1).reshape(n,2,3)
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    u=F.grid_sample(x,grid,padding_mode='reflection',align_corners=False)
    v=F.grid_sample(y,grid,mode='nearest',padding_mode='reflection',align_corners=False)
    valid=v.sum((1,2,3),keepdim=True)>0
    u,v=torch.where(valid,u,x),torch.where(valid,v,y)
    u=u+(.16*rand(n,3,1,1)-.08)
    return u.clamp(-1,1),v
