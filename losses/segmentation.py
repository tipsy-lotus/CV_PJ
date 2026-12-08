import torch
import torch.nn.functional as F

from constants import CLASSES, IGNORE_INDEX


def segmentation_loss(logits, target, config):
    # Reductions use FP32 under AMP. The clamp keeps an all-ignore batch finite.
    logits = logits.float()
    valid = target != IGNORE_INDEX
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX, reduction="sum", weight=(torch.as_tensor(config["class_weights"], device=logits.device, dtype=logits.dtype) if config.get("class_weights") else None))
    ce = ce / valid.sum().clamp_min(1)

    target_ids = target.masked_fill(~valid, 0)
    truth = torch.zeros_like(logits).scatter_(1, target_ids.unsqueeze(1), 1)
    truth = truth * valid.unsqueeze(1)
    probabilities = logits.softmax(dim=1) * valid.unsqueeze(1)
    dims = (0, 2, 3)
    support = truth.sum(dims)
    overlap = (probabilities * truth).sum(dims)
    dice = (2 * overlap + 1e-6) / (probabilities.sum(dims) + support + 1e-6)
    present = support > 0
    dice_loss = ((1 - dice) * present).sum() / present.sum().clamp_min(1)
    return config["ce_weight"] * ce + config["dice_weight"] * dice_loss
