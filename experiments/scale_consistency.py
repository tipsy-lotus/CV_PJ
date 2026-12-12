"""Optional C8 train-time view. No new model parameters, target data or saved RNG."""
import random

import torch
import torch.nn.functional as F

from losses.scale_consistency import (
    batch_stats_without_running_updates, consistency_kl, stable_pixel_mask, supervised_scale_ce,
)


def enabled(config):
    options = config.get('scale_consistency', {})
    return (options.get('enabled', False) and options.get('probability', 0) > 0
            and options.get('weight', 0) > 0 and options.get('scale', 1) < 1)


class ScaleConsistency:
    def __init__(self, config, epoch):
        self.options = config['scale_consistency']
        options = self.options
        self.weight = options['weight'] * min(1., max(0., epoch-options['warmup_epochs'])
                                             / options['ramp_epochs'])
        private_seed = config['experiment']['seed'] + 1000003 * epoch
        self.rng = random.Random(private_seed)
        self.stats = dict(epoch=epoch, private_seed=private_seed,
                          objective=options.get('objective', 'kl'),
                          effective_weight=self.weight, probability=options['probability'],
                          scale=options['scale'], boundary_radius=options['boundary_radius'],
                          attempted_batches=0, auxiliary_batches=0, auxiliary_images=0,
                          auxiliary_valid_pixels=0, warmup_skips=0, gate_skips=0,
                          empty_mask_skips=0, identity_size_skips=0, native_sizes=[])

    def loss(self, model, images, targets, teacher_logits, amp):
        self.stats['attempted_batches'] += 1
        if self.weight == 0:
            self.stats['warmup_skips'] += 1
            return None
        if self.rng.random() >= self.options['probability']:
            self.stats['gate_skips'] += 1
            return None
        size = tuple(max(32, round(dim*self.options['scale']/32)*32) for dim in images.shape[-2:])
        if size == images.shape[-2:]:
            self.stats['identity_size_skips'] += 1
            return None
        support = int(stable_pixel_mask(targets, self.options['boundary_radius']).sum().item())
        if support == 0:
            self.stats['empty_mask_skips'] += 1
            return None
        smaller = F.interpolate(images, size=size, mode='bilinear', align_corners=False)
        with batch_stats_without_running_updates(model):
            with torch.autocast(images.device.type, enabled=amp):
                logits = model(smaller)
        if not isinstance(logits, torch.Tensor):
            raise ValueError('C8 requires the independent C-only logits interface')
        aligned = F.interpolate(logits.float(), size=targets.shape[-2:],
                                mode='bilinear', align_corners=False)
        if self.options.get('objective', 'kl') == 'supervised_ce':
            value = supervised_scale_ce(aligned, targets, self.options['boundary_radius'])
        else:
            value = consistency_kl(teacher_logits, aligned, targets, self.options['boundary_radius'])
        self.stats['auxiliary_batches'] += 1
        self.stats['auxiliary_images'] += len(images)
        self.stats['auxiliary_valid_pixels'] += support
        if list(size) not in self.stats['native_sizes']:
            self.stats['native_sizes'].append(list(size))
        return self.weight * value
