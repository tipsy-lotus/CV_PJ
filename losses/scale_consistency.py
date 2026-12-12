"""Source-only prediction consistency; original CE/Dice supervision is unchanged."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from constants import IGNORE_INDEX


def stable_pixel_mask(target, radius):
    valid = target != IGNORE_INDEX
    if radius == 0:
        return valid
    values = target[:, None].float()
    kernel = 2 * radius + 1
    maximum = F.max_pool2d(values, kernel, stride=1, padding=radius)
    minimum = -F.max_pool2d(-values, kernel, stride=1, padding=radius)
    return valid & (maximum[:, 0] == minimum[:, 0])


def consistency_kl(teacher_logits, student_logits, target, radius=2):
    if teacher_logits.shape != student_logits.shape or teacher_logits.shape[1] != 4:
        raise ValueError('Aligned four-class predictions are required')
    if teacher_logits.shape[0:1] + teacher_logits.shape[2:] != target.shape:
        raise ValueError('Predictions and original supervision coordinates must match')
    valid = stable_pixel_mask(target, radius)
    teacher = teacher_logits.detach().float().softmax(1)
    per_pixel = F.kl_div(student_logits.float().log_softmax(1), teacher,
                         reduction='none').sum(1)
    # FP32 and original valid pixels; all-ignore targets give differentiable zero.
    return ((per_pixel * valid).sum() / valid.sum().clamp_min(1)).clamp_min(0)


@contextmanager
def batch_stats_without_running_updates(model):
    """Auxiliary forward uses training batch statistics without a second BN update."""
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    previous = [m.track_running_stats for m in norms]
    try:
        for norm in norms:
            norm.track_running_stats = False
        yield
    finally:
        for norm, tracking in zip(norms, previous):
            norm.track_running_stats = tracking


def supervised_scale_ce(logits, target, radius=2):
    """Original-coordinate GT, stable interior only; valid-pixel normalization."""
    if logits.ndim != 4 or logits.shape[1] != 4 or logits.shape[:1]+logits.shape[2:] != target.shape:
        raise ValueError('Aligned four-class predictions and GT are required')
    valid = stable_pixel_mask(target, radius)
    per_pixel = F.cross_entropy(logits.float(), target, ignore_index=IGNORE_INDEX, reduction='none')
    return (per_pixel*valid).sum()/valid.sum().clamp_min(1)
