"""HRNetV2-W18 with controlled exchange and normalization ablations."""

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
        self.classifier = nn.Conv2d(sum(channels), len(CLASSES), kernel_size=1)

        # Apply structural edits after initialization so shared convolutions
        # start from identical weights at a fixed seed across all three runs.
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

    def forward(self, x):
        size = x.shape[-2:]
        features = self.backbone(x)
        high = features[0]
        aligned = [high] + [
            F.interpolate(f, size=high.shape[-2:], mode="bilinear", align_corners=False)
            for f in features[1:]
        ]
        logits = self.classifier(torch.cat(aligned, dim=1))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
