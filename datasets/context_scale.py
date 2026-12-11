"""Shrink the entire already-augmented view; ignore padding in all losses/metrics."""
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from constants import IGNORE_INDEX


def shrink_view(image, target, scale):
    if image.ndim != 3 or image.shape[0] != 3 or target.shape != image.shape[-2:]:
        raise ValueError('Expected aligned CHW RGB and HW target')
    if not 0 < scale <= 1:
        raise ValueError('scale must be in (0, 1]')
    height, width = target.shape
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (height-h)//2, (width-w)//2
    if (h, w) == (height, width):
        return image, target, (0, 0, height, width)
    output = image.mean((-2, -1), keepdim=True).expand_as(image).clone()
    output[:, top:top+h, left:left+w] = F.interpolate(
        image[None], size=(h, w), mode='bilinear', align_corners=False,
        antialias=True)[0]
    mask = torch.full_like(target, IGNORE_INDEX)
    mask[top:top+h, left:left+w] = resize_labels(target, (h, w))
    if not (mask != IGNORE_INDEX).any():
        # Do not turn a usable image into an all-ignore batch/skip an update.
        return image, target, (0, 0, height, width)
    return output, mask, (top, left, h, w)


def resize_labels(target, size):
    # nearest-exact preserves discrete class/region IDs without inventing labels.
    return F.interpolate(target[None, None].double(), size=size,
                         mode='nearest-exact')[0, 0].to(target.dtype)


class ContextScaleDataset(Dataset):
    def __init__(self, base, options):
        self.base, self.options, self.pairs = base, dict(options), base.pairs
        self._rng, self._seed = None, None

    def __len__(self):
        return len(self.base)

    def _generator(self):
        # Separate from the global Python/NumPy/Torch RNGs used by the baseline.
        # Existing train loop reseeds every epoch; DataLoader seeds each worker.
        seed = torch.initial_seed()
        if self._seed != seed:
            self._seed = seed
            self._rng = random.Random(seed ^ 0xC7C07E57)
        return self._rng

    def __getitem__(self, index):
        image, target = self.base[index]
        rng = self._generator()
        if rng.random() >= self.options['probability']:
            return image, target
        scale = rng.uniform(self.options['min_scale'], self.options['max_scale'])
        image, target, _ = shrink_view(image, target, scale)
        return image, target


def wrap_context_scale(dataset, config):
    options = config.get('context_scale', {})
    if not options.get('enabled') or options['probability'] == 0:
        return dataset
    return ContextScaleDataset(dataset, options)
