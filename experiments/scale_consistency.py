"""Optional C8 train-time view. No new model parameters, target data or saved RNG."""
import random

import torch
import torch.nn.functional as F

from losses.scale_consistency import (
    batch_stats_without_running_updates, consistency_kl, stable_pixel_mask,
)


def enabled(config):
    return config.get("scale_consistency", {}).get("enabled", False)


class ScaleConsistency:
    def __init__(self, config, epoch):
        self.options = config['scale_consistency']
        options = self.options
        progress = (epoch - options["warmup_epochs"]) / options["ramp_epochs"]
        self.weight = options["weight"] * min(1.0, max(0.0, progress))
        # Keep C8 sampling independent of the AB augmentation RNG and replayable on resume.
        private_seed = config['experiment']['seed'] + 1000003 * epoch
        self.rng = random.Random(private_seed)
        self.batches = 0

    def loss(self, model, images, targets, teacher_logits, amp):
        if self.weight == 0 or self.rng.random() >= self.options["probability"]:
            return None
        size = tuple(max(32, round(dim * self.options["scale"] / 32) * 32) for dim in images.shape[-2:])
        if size == images.shape[-2:]:
            return None
        valid = stable_pixel_mask(targets, self.options["boundary_radius"])
        if not valid.any():
            return None
        smaller = F.interpolate(images, size=size, mode='bilinear', align_corners=False)
        with batch_stats_without_running_updates(model):
            with torch.autocast(images.device.type, enabled=amp):
                # The ABC training model returns two heads. Only semantic logits enter KL.
                logits = model(smaller)["logits"]
        aligned = F.interpolate(logits.float(), size=targets.shape[-2:],
                                mode='bilinear', align_corners=False)
        self.batches += 1
        return self.weight * consistency_kl(teacher_logits, aligned, valid)
