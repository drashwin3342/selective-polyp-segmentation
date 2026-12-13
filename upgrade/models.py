"""Segmenters for the upgraded study. Every model maps a [-1, 1] RGB batch to one logit map
at the input resolution and accepts `base_only` for compatibility with src/transfer.py.

  mnv2_fpn     MobileNetV2 encoder + light FPN decoder (the released architecture, base path only)
  lraspp_mnv3  torchvision LR-ASPP MobileNetV3-Large
  pvtv2_b0_fpn PVTv2-b0 encoder (timm) + light FPN decoder   ~3.7 M parameters
  pvtv2_b2_fpn PVTv2-b2 encoder (timm) + light FPN decoder   ~25 M parameters (Polyp-PVT backbone)
"""
import torch
from torch import nn
import torch.nn.functional as F


def cbr(i, o, k=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class FPNDecoder(nn.Module):
    """Top-down fusion of four pyramid levels into a stride-4 logit map."""

    def __init__(self, chans, width=64):
        super().__init__()
        self.lateral = nn.ModuleList(cbr(c, width) for c in chans)
        self.smooth = nn.ModuleList(cbr(width, width, 3) for _ in chans)
        self.head = nn.Sequential(cbr(width * len(chans), width, 3), nn.Conv2d(width, 1, 1))

    def forward(self, feats, size):
        x = None
        outs = []
        for f, lat, sm in zip(reversed(feats), reversed(self.lateral), reversed(self.smooth)):
            y = lat(f)
            if x is not None:
                y = y + F.interpolate(x, size=y.shape[-2:], mode='bilinear', align_corners=False)
            x = sm(y)
            outs.append(x)
        top = outs[-1].shape[-2:]
        fused = torch.cat([F.interpolate(o, size=top, mode='bilinear', align_corners=False) for o in outs], 1)
        return F.interpolate(self.head(fused), size=size, mode='bilinear', align_corners=False)


class Normalized(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('sd', torch.tensor([.229, .224, .225])[None, :, None, None])

    def norm(self, x):
        return ((x + 1) / 2 - self.mu) / self.sd


class TimmFPN(Normalized):
    def __init__(self, name, pretrained=True, width=64):
        super().__init__()
        import timm
        try:
            self.encoder = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
            chans = self.encoder.feature_info.channels()
            self.staged = False
        except Exception as err:  # older or newer timm without features_only for this model
            print(f'timm features_only unavailable for {name} ({err}); using stage outputs instead')
            self.encoder = timm.create_model(name, pretrained=pretrained, num_classes=0)
            chans = [s.blocks[-1].mlp.fc2.out_features if hasattr(s, 'blocks') else None for s in self.encoder.stages]
            self.staged = True
        self.decoder = FPNDecoder(chans, width)

    def features(self, x):
        if not self.staged:
            return self.encoder(x)
        x = self.encoder.patch_embed(x)          # B, H, W, C
        feats = []
        for stage in self.encoder.stages:        # each stage returns B, C, H, W
            x = stage(x)
            feats.append(x)
        return feats

    def forward(self, x, base_only=True):
        return self.decoder(self.features(self.norm(x)), x.shape[-2:])


class MobileNetV2FPN(Normalized):
    def __init__(self, pretrained=True, width=48):
        super().__init__()
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        w = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = mobilenet_v2(weights=w).features[:17]
        self.taps = (3, 6, 13, 16)            # strides 4, 8, 16, 32
        self.decoder = FPNDecoder((24, 32, 96, 160), width)

    def forward(self, x, base_only=True):
        z, feats = self.norm(x), []
        for i, layer in enumerate(self.encoder):
            z = layer(z)
            if i in self.taps:
                feats.append(z)
        return self.decoder(feats, x.shape[-2:])


class LRASPP(Normalized):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        w = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=w, num_classes=1)

    def forward(self, x, base_only=True):
        return self.net(self.norm(x))['out']


def build(name, pretrained=True):
    if name == 'mnv2_fpn':
        return MobileNetV2FPN(pretrained)
    if name == 'lraspp_mnv3':
        return LRASPP(pretrained)
    if name == 'pvtv2_b0_fpn':
        return TimmFPN('pvt_v2_b0', pretrained)
    if name == 'pvtv2_b2_fpn':
        return TimmFPN('pvt_v2_b2', pretrained)
    raise ValueError(name)


NAMES = ('mnv2_fpn', 'lraspp_mnv3', 'pvtv2_b0_fpn', 'pvtv2_b2_fpn')
