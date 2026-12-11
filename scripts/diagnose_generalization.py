"""Frozen-checkpoint diagnostics on a fixed SOURCE validation subset; no training.

Run as python -m scripts.diagnose_generalization --models models.json --output run.json.
models.json maps names to checkpoint paths. No target-domain labels or leaderboard queries.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.data import CORRUPTIONS, SyntheWorld, choose_pairs, read_pairs
from experiments.runtime import load_model, replace_json
from metrics.segmentation import SegmentationMetrics


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def zoom_out(images, factor=0.5):
    """Full image shrunk onto its mean-color canvas; return content rectangle."""
    if not 0 < factor <= 1:
        raise ValueError('factor must be in (0, 1]')
    height, width = images.shape[-2:]
    h, w = max(1, round(height * factor)), max(1, round(width * factor))
    top, left = (height - h) // 2, (width - w) // 2
    canvas = images.mean((-2, -1), keepdim=True).expand_as(images).clone()
    canvas[..., top:top+h, left:left+w] = F.interpolate(
        images, size=(h, w), mode='bilinear', align_corners=False)
    return canvas, (top, left, h, w)


def restore_logits(logits, box, size):
    top, left, height, width = box
    return F.interpolate(logits[..., top:top+height, left:left+width].float(),
                         size=size, mode='bilinear', align_corners=False)


def scale_stress_view(images, condition):
    """Keep downsampled RGB identical while varying only its surrounding canvas."""
    if condition not in ('zoom_out_half', 'native_half'):
        raise ValueError('Unknown scale stress condition')
    canvas, box = zoom_out(images)
    if condition == 'zoom_out_half':
        return canvas, box
    top, left, height, width = box
    content = canvas[..., top:top+height, left:left+width].contiguous()
    return content, (0, 0, height, width)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('../data/syntheworld'))
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--conditions', nargs='+',
                        choices=['clean', *CORRUPTIONS, 'zoom_out_half', 'native_half'],
                        help='Optional subset including clean; default seven conditions unchanged')
    args = parser.parse_args()
    conditions = args.conditions or ['clean', *CORRUPTIONS, 'zoom_out_half']
    if 'clean' not in conditions or len(conditions) != len(set(conditions)):
        parser.error('Conditions must include clean and contain no duplicates')
    if args.output.exists():
        raise FileExistsError('Use a unique output; never overwrite a completed diagnostic')
    if not torch.cuda.is_available():
        raise RuntimeError('This diagnostic expects the configured GPU environment')
    device = torch.device('cuda')
    models = json.loads(args.models.read_text(encoding='utf-8-sig'))
    pairs = choose_pairs(read_pairs(args.root)['validation'], args.limit, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    record = {
        'purpose': 'frozen source-validation stress diagnostic; not a training or target-domain result',
        'seed': args.seed, 'count': len(pairs), 'size': 512, 'batch_size': args.batch_size,
        'amp': True, 'manifest_sha256': sha256(args.root / 'pairs.csv'),
        'script_sha256': sha256(__file__),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'git_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda},
        'samples': [{'id': p.id, 'image_sha256': sha256(p.image), 'mask_sha256': sha256(p.mask)} for p in pairs],
        'conditions': conditions,
        'zoom_definition': 'Whole RGB image downsampled 512->256, centered on per-image mean-color 512 canvas; content logits cropped and bilinear upsampled to original 512 GT. Scale + resampling + padding stress, not pure scale or small-region IoU.',
        'native_definition': 'Exact same 256 RGB content as zoom_out_half, passed directly as 256 input without external canvas; full logits bilinear restored to the same original 512 GT. Differences also include network boundary/receptive-field context, not a pure texture or object-scale causal test.',
        'results': {},
    }
    expected_support = None
    for name, path in models.items():
        model, config = load_model(Path(path), device)
        if config['data']['size'] != 512:
            raise ValueError('All checkpoints must use the same 512 inference geometry')
        result = {'checkpoint_sha256': sha256(path), 'conditions': {}}
        record['results'][name] = result
        for condition in record['conditions']:
            dataset = SyntheWorld(pairs, 512, corruption=condition if condition in CORRUPTIONS else None,
                                 seed=args.seed)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
            metric = SegmentationMetrics(device)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for images, targets in loader:
                images, targets = images.to(device), targets.to(device)
                box = None
                if condition in ('zoom_out_half', 'native_half'):
                    images, box = scale_stress_view(images, condition)
                with torch.autocast('cuda', enabled=True):
                    logits = model(images)
                if box is not None:
                    logits = restore_logits(logits, box, targets.shape[-2:])
                metric.update(logits.argmax(1), targets)
            torch.cuda.synchronize()
            matrix = metric.confusion.cpu()
            support = matrix.sum(1).tolist()
            if expected_support is None:
                expected_support = support
            if support != expected_support:
                raise AssertionError('GT support changed between models/conditions')
            values = metric.compute()
            values.update(seconds=time.perf_counter()-started,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                          confusion=matrix.tolist(), gt_support=support)
            result['conditions'][condition] = values
            replace_json(args.output, record)
            print(f'{name} {condition}: Dice={values["mean_dice"]:.6f}', flush=True)
        clean = result['conditions']['clean']['mean_dice']
        result['dice_drops'] = {c: clean-v['mean_dice'] for c, v in result['conditions'].items() if c != 'clean'}
        del model, logits, images, targets
        torch.cuda.empty_cache()
    record['complete'] = True
    replace_json(args.output, record)


if __name__ == '__main__':
    main()
