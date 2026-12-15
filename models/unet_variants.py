"""Independent D7-D11 experiments. All encoders start from random weights."""

import torch
from torch import nn
from torch.nn import functional as F
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoderBlock

from constants import CLASSES
from models.hrnet import IBN
from models.segnext import MSCANTiny
from models.unet import ResearchUNet


class MSCANUNet(nn.Module):
    """D8 starts from the same three scales as the D5 LightHam head."""

    def __init__(self, skip4=False):
        super().__init__()
        self.backbone = MSCANTiny()
        self.blocks = nn.ModuleList([
            UnetDecoderBlock(256, 160, 256),
            UnetDecoderBlock(256, 64, 128),
            UnetDecoderBlock(128, 0, 64),
            UnetDecoderBlock(64, 0, 32),
            UnetDecoderBlock(32, 0, 16),
        ])
        self.head = nn.Conv2d(16, len(CLASSES), 3, padding=1)
        # Creating this last preserves the initialization of all common layers.
        self.skip4 = nn.Conv2d(32, 64, 1, bias=False) if skip4 else None

    def forward(self, x):
        h, w = x.shape[-2:]
        f4, f8, f16, f32 = self.backbone(x)
        z = self.blocks[0](f32, *f16.shape[-2:], f16)
        z = self.blocks[1](z, *f8.shape[-2:], f8)
        z = self.blocks[2](z, *f4.shape[-2:])
        if self.skip4 is not None:
            z = z + self.skip4(f4)
        z = self.blocks[3](z, h // 2, w // 2)
        return self.head(self.blocks[4](z, h, w))


class PyramidContext(nn.Module):
    """D9 adds pooled context only at the deepest ResNet feature map."""

    def __init__(self):
        super().__init__()
        self.paths = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(grid), nn.Conv2d(512, 64, 1, bias=False),
                          nn.GroupNorm(8, 64), nn.ReLU())
            for grid in (1, 2, 4)
        )
        self.project = nn.Conv2d(3 * 64, 512, 1, bias=False)

    def forward(self, x):
        contexts = [F.interpolate(path(x), size=x.shape[-2:], mode="bilinear",
                                  align_corners=False) for path in self.paths]
        return x + self.project(torch.cat(contexts, dim=1))


class SobelPyramid(nn.Module):
    """D10 extracts image gradients without any mask or dataset statistics."""

    def __init__(self):
        super().__init__()
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        dx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 4
        self.register_buffer("kernels", torch.stack((dx, dx.t())).unsqueeze(1))
        self.layers = nn.ModuleList()
        self.projections = nn.ModuleList()
        for cin, width, skip_channels in ((3, 16, 64), (16, 32, 64), (32, 64, 128)):
            self.layers.append(nn.Sequential(
                nn.Conv2d(cin, width, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(),
            ))
            self.projections.append(nn.Conv2d(width, skip_channels, 1, bias=False))

    def gradients(self, rgb):
        with torch.autocast(rgb.device.type, enabled=False):
            gray = (rgb.float() * self.luma.float()).sum(dim=1, keepdim=True)
            xy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), self.kernels.float())
            magnitude = torch.linalg.vector_norm(xy, dim=1, keepdim=True)
            return torch.cat((xy, magnitude), dim=1)

    def forward(self, rgb, features):
        x = self.gradients(rgb)
        result = list(features)
        for i, (layer, project) in enumerate(zip(self.layers, self.projections), start=1):
            x = layer(x)
            result[i] = features[i] + project(x)
        return result


class ResNetUNet(ResearchUNet):
    """One change per run, applied after the baseline weights are initialized."""

    def __init__(self, modules, variant):
        super().__init__(modules)
        self.variant = variant
        if variant == "ibn":
            for stage in (self.encoder.layer1, self.encoder.layer2):
                for block in stage:
                    block.bn1 = IBN(block.bn1.num_features)
        elif variant == "pyramid":
            self.context = PyramidContext()
        elif variant == "sobel":
            self.edges = SobelPyramid()
        elif variant == "shape":
            self.shape_head = nn.Conv2d(16, 1, 1)
        else:
            raise ValueError(f"Unknown ResNet U-Net variant: {variant}")

    def forward(self, x):
        self.check_input_shape(x)
        features = self.encoder(x)
        if self.variant == "pyramid":
            features = [*features[:-1], self.context(features[-1])]
        elif self.variant == "sobel":
            features = self.edges(x, features)
        decoded = self.decoder(features)
        logits = self.segmentation_head(decoded)
        if self.training and self.variant == "shape":
            return {"logits": logits, "shape": self.shape_head(decoded)}
        return logits
