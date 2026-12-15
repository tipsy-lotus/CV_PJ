"""SegNeXt-T for four-class segmentation, with an MSCAN-T backbone and LightHam head."""

import torch
from timm.layers import DropPath
from torch import nn
from torch.nn import functional as F

from constants import CLASSES


class MultiScaleAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU())
        self.local = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.strips = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, width, (1, k), padding=(0, k // 2), groups=width),
                nn.Conv2d(width, width, (k, 1), padding=(k // 2, 0), groups=width),
            ) for k in (7, 11, 21)
        )
        self.mix = nn.Conv2d(width, width, 1)
        self.out = nn.Conv2d(width, width, 1)

    def forward(self, x):
        value = self.pre(x)
        local = self.local(value)
        context = local
        for strip in self.strips:
            context = context + strip(local)
        return x + self.out(value * self.mix(context))


class MSCABlock(nn.Module):
    def __init__(self, width, expansion, drop):
        super().__init__()
        hidden = width * expansion
        self.attention = nn.Sequential(nn.BatchNorm2d(width), MultiScaleAttention(width))
        self.ffn = nn.Sequential(
            nn.BatchNorm2d(width), nn.Conv2d(width, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(), nn.Conv2d(hidden, width, 1),
        )
        self.scale1 = nn.Parameter(torch.full((width, 1, 1), 0.01))
        self.scale2 = nn.Parameter(torch.full((width, 1, 1), 0.01))
        self.drop = DropPath(drop)

    def forward(self, x):
        x = x + self.drop(self.scale1 * self.attention(x))
        return x + self.drop(self.scale2 * self.ffn(x))


class MSCANTiny(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (32, 64, 160, 256)
        depths = (3, 3, 5, 2)
        rates = iter(torch.linspace(0, 0.1, sum(depths)).tolist())
        self.stages = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i, (width, depth, expansion) in enumerate(zip(widths, depths, (8, 8, 4, 4))):
            if i == 0:
                embed = nn.Sequential(
                    nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16),
                    nn.GELU(), nn.Conv2d(16, width, 3, stride=2, padding=1),
                    nn.BatchNorm2d(width),
                )
            else:
                embed = nn.Sequential(
                    nn.Conv2d(widths[i - 1], width, 3, stride=2, padding=1),
                    nn.BatchNorm2d(width),
                )
            blocks = [MSCABlock(width, expansion, next(rates)) for _ in range(depth)]
            self.stages.append(nn.Sequential(embed, *blocks))
            self.norms.append(nn.LayerNorm(width))

    def forward(self, x):
        pyramid = []
        for stage, norm in zip(self.stages, self.norms):
            x = norm(stage(x).movedim(1, -1)).movedim(-1, 1).contiguous()
            pyramid.append(x)
        return pyramid


class SpatialNMF(nn.Module):
    """Per-image nonnegative decomposition, with no state shared across inputs."""

    def __init__(self, channels, rank=16):
        super().__init__()
        # A fixed initialization makes evaluation independent of RNG and batching.
        self.register_buffer("eval_basis", F.normalize(torch.rand(1, channels, rank), dim=1))

    @staticmethod
    def update_coefficients(x, basis, coef):
        gram = basis.transpose(1, 2) @ basis
        return coef * (x.transpose(1, 2) @ basis) / (coef @ gram + 1e-6)

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            x = features.float().flatten(2)
            with torch.no_grad():
                basis = self.eval_basis.expand(x.size(0), -1, -1).float()
                if self.training:
                    basis = F.normalize(torch.rand_like(basis), dim=1)
                coef = (x.transpose(1, 2) @ basis).softmax(-1)
                for _ in range(6 if self.training else 7):
                    coef = self.update_coefficients(x, basis, coef)
                    gram = coef.transpose(1, 2) @ coef
                    basis = basis * (x @ coef) / (basis @ gram + 1e-6)
            # Only the last coefficient update and reconstruction need a graph.
            coef = self.update_coefficients(x, basis, coef)
            reconstructed = basis @ coef.transpose(1, 2)
        return reconstructed.reshape_as(features).to(features.dtype)


class LightHamHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(64 + 160 + 256, 256, 1, bias=False),
            nn.GroupNorm(32, 256), nn.ReLU(),
        )
        self.hamburger = nn.Sequential(
            nn.Conv2d(256, 256, 1), nn.ReLU(), SpatialNMF(256),
            nn.Conv2d(256, 256, 1, bias=False), nn.GroupNorm(32, 256),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(256, 256, 1, bias=False), nn.GroupNorm(32, 256), nn.ReLU(),
            nn.Dropout2d(0.1), nn.Conv2d(256, len(CLASSES), 1),
        )

    def forward(self, pyramid):
        _, high, mid, low = pyramid
        aligned = [F.interpolate(t, size=high.shape[-2:], mode="bilinear", align_corners=False)
                   for t in (mid, low)]
        x = self.squeeze(torch.cat([high, *aligned], dim=1))
        return self.classifier(F.relu(x + self.hamburger(x)))


class SegNeXtTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = MSCANTiny()
        self.decoder = LightHamHead()

    def forward(self, x):
        logits = self.decoder(self.backbone(x))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
