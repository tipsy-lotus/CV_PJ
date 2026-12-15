"""D11 auxiliary distance-to-boundary regression on augmented training masks."""

import torch
from torch.nn import functional as F

from constants import IGNORE_INDEX


@torch.no_grad()
def shape_target(target, radius):
    """Normalized, clipped chessboard distance to the nearest semantic edge.

    Both sides of an eight-connected class transition are at distance zero.
    A distance capped at radius depends only on labels within that radius.
    Exclude pixels whose neighborhood includes unknown labels.
    """
    if radius < 1:
        raise ValueError("Shape radius must be positive")
    labels = target.float().unsqueeze(1)
    valid = F.max_pool2d((labels == IGNORE_INDEX).float(), 2 * radius + 1, 1, radius) == 0
    high = F.max_pool2d(labels, 3, 1, 1)
    low = -F.max_pool2d(-labels, 3, 1, 1)
    edge = (high != low).float()
    distance = 1 - edge
    for _ in range(1, radius):
        edge = F.max_pool2d(edge, 3, 1, 1)
        distance.add_(1 - edge)
    return distance / radius, valid


def shape_loss(logits, target, radius):
    distance, valid = shape_target(target, radius)
    error = F.smooth_l1_loss(logits.float().sigmoid(), distance, reduction="none", beta=0.1)
    return (error * valid).sum() / valid.sum().clamp_min(1)
