"""Training-only C7 geometry diagnosis; optional manual two-batch AMP check."""
import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import label

from datasets.context_scale import resize_labels, shrink_view
from datasets.data import SyntheWorld, choose_pairs, read_pairs
from experiments.runtime import read_config, replace_json


def region_survival(target, box, thresholds, minimum):
    """Track original component IDs through EXACT label resampling, not model IoU."""
    _, _, height, width = box
    pixels = target.numpy()
    result = {}
    for cls in (1, 2, 3):
        ids, count = label(pixels == cls, np.ones((3, 3)))
        areas = np.bincount(ids.ravel(), minlength=count+1)[1:]
        surviving = np.unique(resize_labels(torch.from_numpy(ids), (height, width)).numpy())
        visible = np.isin(np.arange(1, count+1), surviving)
        normalized = areas / pixels.size
        bins = {'micro': normalized < minimum,
                'small': (normalized >= minimum) & (normalized <= thresholds[cls][0])}
        result[str(cls)] = {name: {'support': int(selected.sum()),
                                  'survived': int((selected & visible).sum())}
                            for name, selected in bins.items()}
    return result


def geometry(config, pairs):
    # Geometry of a complete 512 view before baseline random cropping, not epoch exposure.
    base = SyntheWorld(pairs, config['data']['size'])
    options = config['context_scale']
    evaluation = config['evaluation']
    rows = []
    started = perf_counter()
    for index, pair in enumerate(pairs):
        image, target = base[index]
        seed = int.from_bytes(hashlib.blake2b(
            f"{config['experiment']['seed']}:{pair.id}".encode(), digest_size=8).digest(), 'little')
        rng = random.Random(seed)
        selected = rng.random() < options['probability']
        scale = rng.uniform(options['min_scale'], options['max_scale']) if selected else 1.0
        _, output, box = shrink_view(image, target, scale)
        if not torch.isin(output, torch.tensor([0, 1, 2, 3, 255])).all():
            raise ValueError('Invalid transformed class IDs')
        rows.append(dict(id=pair.id, mask_sha256=hashlib.sha256(pair.mask.read_bytes()).hexdigest(),
                         image_sha256=hashlib.sha256(pair.image.read_bytes()).hexdigest(),
                         selected=selected, drawn_scale=scale, content_box=list(box),
                         original_pixels=[int((target == cls).sum()) for cls in range(4)],
                         output_pixels=[int((output == cls).sum()) for cls in range(4)],
                         ignored_after=int((output == 255).sum()),
                         output_shape=list(output.shape),
                         regions=region_survival(target, box, evaluation['region_thresholds'],
                                                 evaluation['region_min_area'])))
    before = np.array([r['original_pixels'] for r in rows]).sum(0)
    after = np.array([r['output_pixels'] for r in rows]).sum(0)
    summary = dict(samples=len(rows), selected_for_shrink=sum(r['selected'] for r in rows),
                   original_pixels=before.tolist(), output_pixels=after.tolist(),
                   original_pixel_fractions=(before/before.sum()).tolist(),
                   output_pixel_fractions=(after/after.sum()).tolist(),
                   ignored_fraction_after=sum(r['ignored_after'] for r in rows)/(len(rows)*config['data']['size']**2),
                   geometry_seconds=perf_counter()-started, regions={})
    for cls in ('1', '2', '3'):
        summary['regions'][cls] = {}
        for bucket in ('micro', 'small'):
            selected_rows = [r for r in rows if r['selected']]
            support = sum(r['regions'][cls][bucket]['support'] for r in selected_rows)
            survived = sum(r['regions'][cls][bucket]['survived'] for r in selected_rows)
            summary['regions'][cls][bucket] = dict(selected_view_support=support,
                selected_view_survived=survived,
                disappearance_fraction=(support-survived)/support if support else None)
    return dict(summary=summary, per_image=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/class_scale/C7_context_scale_local.yaml'))
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--samples', type=int, default=128)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--engineering', action='store_true', help='Explicitly run two temporary real AMP batches')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a unique output path')
    torch.set_num_threads(2)
    config = read_config(args.config)
    if not config.get('context_scale', {}).get('enabled'):
        raise ValueError('Enabled C7 configuration required')
    train = read_pairs(args.data_root)['train']
    if not 1 <= args.samples <= len(train):
        raise ValueError('Invalid training sample count')
    manifest = hashlib.sha256((args.data_root/'pairs.csv').read_bytes()).hexdigest()
    config['data'].update(root=str(args.data_root), manifest_sha256=manifest)
    result = geometry(config, choose_pairs(train, args.samples, config['experiment']['seed']))
    result.update(purpose='training-only geometry; no validation, predictions or formal experiment',
                  geometry_scope='complete resized views without baseline crop/flip; fixed per-ID seeds, not realized epochs',
                  region_definition='original eight-connected semantic region IDs retained after nearest-exact resampling; no predictions/IoU/instances; Other excluded',
                  manifest_sha256=manifest, config=config,
                  source_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  source_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
                  implementation_sha256=hashlib.sha256(Path('datasets/context_scale.py').read_bytes()).hexdigest(),
                  diagnostic_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.engineering:
        from scripts.check_target_crop import engineering
        result['engineering'] = engineering(config, train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    replace_json(args.output, result)
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
