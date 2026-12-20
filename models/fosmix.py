"""Training-only FOSMix, adapted from the method at github.com/Reo-I/FOSMix."""
import math

import segmentation_models_pytorch as smp
import torch
from torch import nn

from constants import IGNORE_INDEX
from losses.segmentation import segmentation_loss


def cosine_basis(size):
    """Orthonormal DCT-II matrix for square training crops."""
    index = torch.arange(size, dtype=torch.float64)
    basis = torch.cos((math.pi / size) * index[:, None] * (index + 0.5))
    basis[0] /= math.sqrt(2)
    return (basis * math.sqrt(2 / size)).float()


def match_coefficients(coeff, donors):
    """Assign each source frequency the donor value of the same rank, per RGB channel."""
    values, positions = coeff.flatten(2).sort(dim=-1)
    return torch.empty_like(values).scatter_(2, positions, values[donors]).view_as(coeff)


class FOSMix(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("basis", cosine_basis(size), persistent=False)
        self.generator = smp.Unet(encoder_name="resnet18", encoder_weights=None,
                                  decoder_attention_type="scse", classes=3)

    def forward(self, images):
        if len(images) < 2:
            raise ValueError("FOSMix needs at least two training images")
        order = torch.randperm(len(images), device=images.device)
        donors = torch.empty_like(order)
        donors[order] = order.roll(1)
        mask_logits = self.generator(images)
        # Keep rank matching, transforms and mask regularization in FP32 under AMP.
        with torch.autocast(images.device.type, enabled=False):
            keep = mask_logits.float().sigmoid()
            d = self.basis
            source = d @ images.float() @ d.T
            full = match_coefficients(source, donors)
            optimal = torch.lerp(full, source, keep)
            return d.T @ full @ d, d.T @ optimal @ d, keep


def fosmix_losses(model, mixer, images, targets, config):
    """Return supervised + mask loss and a model-only consistency term."""
    full, optimal, keep = mixer(images)
    opt_logits = model(optimal.rot90(1, (-2, -1))).rot90(-1, (-2, -1))
    full_logits = model(full)
    original_logits = model(images)
    options = config["fosmix"]
    supervised = sum(segmentation_loss(logits, targets, config["loss"])
                     for logits in (original_logits, full_logits, opt_logits))
    variance, mean = torch.var_mean(keep)
    penalty = options["sparsity"] * mean + options["inverse_variance"] / (variance + 1e-6)
    valid = targets.ne(IGNORE_INDEX)
    distance = (opt_logits.float() - full_logits.float()).abs().mean(1)
    consistency = (distance * valid).sum() / valid.sum().clamp_min(1)
    return supervised + penalty, options["consistency"] * consistency
