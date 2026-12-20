"""HRNetV2-W18 with controlled exchange and normalization ablations."""

import math

import timm
import torch
from torch import nn
from torch.nn import functional as F

from constants import CLASSES
from models import HRNET_VARIANTS


class IndependentBranches(nn.Module):
    """D2 keeps each residual path and drops the entire exchange subgraph."""

    def __init__(self, branches):
        super().__init__()
        self.branches = branches

    def forward(self, features):
        return [branch(x) for branch, x in zip(self.branches, features)]


class IBN(nn.Module):
    """Apply instance and batch normalization to disjoint channel halves."""

    def __init__(self, channels):
        super().__init__()
        self.instance = nn.InstanceNorm2d(channels // 2, affine=True)
        self.batch = nn.BatchNorm2d(channels // 2)

    def forward(self, x):
        first, second = x.chunk(2, dim=1)
        return torch.cat((self.instance(first), self.batch(second)), dim=1)


class PrototypeHead(nn.Module):
    """Cosine classifier. The first K vectors describe class 0 (Other)."""

    def __init__(self, channels, other_count):
        super().__init__()
        self.other_count = other_count
        self.project = nn.Conv2d(channels, 128, 1, bias=False)
        # Draw shared vectors first so changing K preserves their initialization.
        shared = torch.randn(len(CLASSES), 128)
        extra = torch.randn(other_count - 1, 128)
        self.prototypes = nn.Parameter(torch.cat((shared[:1], extra, shared[1:])))

    def forward(self, x, *, return_other=False):
        features = self.project(x)
        # Keep normalization and log-mean-exp stable under mixed precision.
        with torch.autocast(x.device.type, enabled=False):
            pixels = F.normalize(features.float(), dim=1, eps=1e-6)
            vectors = F.normalize(self.prototypes.float(), dim=1, eps=1e-6)
            scores = F.conv2d(pixels, vectors[:, :, None, None]) * 16.0
            other = scores[:, :self.other_count]
            pooled = other.logsumexp(dim=1, keepdim=True) - math.log(self.other_count)
            logits = torch.cat((pooled, scores[:, self.other_count:]), dim=1)
        return (logits, other) if return_other else logits


class HRNetV2(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in HRNET_VARIANTS:
            raise ValueError(f"Unknown HRNet variant: {variant}")
        # Empty feature_location selects the native W18 branches, without
        # the channel expansion layers of the ImageNet classification head.
        self.backbone = timm.create_model(
            "hrnet_w18", pretrained=False, features_only=True,
            feature_location="", out_indices=(1, 2, 3, 4),
        )
        channels = self.backbone.feature_info.channels()
        if list(channels) != [18, 36, 72, 144]:
            raise RuntimeError(f"Unexpected HRNet-W18 feature channels: {channels}")
        if variant in ("single_prototype", "multi_prototype"):
            count = 4 if variant == "multi_prototype" else 1
            self.classifier = PrototypeHead(sum(channels), count)
        else:
            self.classifier = nn.Conv2d(sum(channels), len(CLASSES), kernel_size=1)

        # Apply structural edits after initialization so shared convolutions
        # start from identical weights at a fixed seed across the HRNet runs.
        if variant == "no_exchange":
            for stage in (self.backbone.stage2, self.backbone.stage3, self.backbone.stage4):
                for i, module in enumerate(stage):
                    stage[i] = IndependentBranches(module.branches)
        elif variant == "shallow_ibn":
            paths = [self.backbone.layer1]
            for module in self.backbone.stage2:
                paths.extend(module.branches)
            for path in paths:
                for block in path:
                    block.bn1 = IBN(block.bn1.num_features)

    def forward(self, x, *, return_other=False):
        size = x.shape[-2:]
        features = self.backbone(x)
        high = features[0]
        aligned = [high] + [
            F.interpolate(f, size=high.shape[-2:], mode="bilinear", align_corners=False)
            for f in features[1:]
        ]
        fused = torch.cat(aligned, dim=1)
        if return_other:
            logits, other = self.classifier(fused, return_other=True)
            return (F.interpolate(logits, size=size, mode="bilinear", align_corners=False),
                    F.interpolate(other, size=size, mode="bilinear", align_corners=False))
        logits = self.classifier(fused)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
