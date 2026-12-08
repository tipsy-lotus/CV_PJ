import numpy as np
import torch
from PIL import Image
from torch.utils.data import WeightedRandomSampler

def class_aware_sampler(dataset, seed):
    # Only inspect the active training split; never validation/test.
    presence = []
    for pair in dataset.pairs:
        with Image.open(pair.mask) as image:
            values = np.unique(np.array(image))
        presence.append([c in values for c in range(4)])
    presence = np.asarray(presence, dtype=float)
    frequency = presence.sum(0)
    weights = (presence / np.maximum(frequency,1)).sum(1)
    if not weights.any():
        raise ValueError("No labeled training samples for sampling")
    return WeightedRandomSampler(torch.as_tensor(weights),len(weights),replacement=True,
                                 generator=torch.Generator().manual_seed(seed))
