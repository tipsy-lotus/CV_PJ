"""Cached train-only geometry simulation; semantic regions are not object instances."""
import argparse
import hashlib
import inspect
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.ndimage import label
import yaml

VERSION = 'crop-exposure-v2'
NAMES = ('buildings', 'water', 'trees')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def bins(areas, pixels, thresholds, minimum):
    a = np.asarray(areas, dtype=float) / pixels
    low, high = thresholds
    return [int((a < minimum).sum()), int(((a >= minimum) & (a <= low)).sum()),
            int(((a > low) & (a <= high)).sum()), int((a > high).sum())]


def analyze_mask(mask, augment, size, thresholds, minimum):
    source = np.asarray(mask)
    if source.ndim != 2 or not np.isin(source, [0, 1, 2, 3, 255]).all():
        raise ValueError('Invalid training semantic label')
    ids = np.zeros(source.shape, dtype=np.int32)
    components = []
    offset = 0
    for cls in range(1, 4):
        regions, count = label(source == cls, np.ones((3, 3)))
        areas = np.bincount(regions.ravel(), minlength=count + 1)[1:]
        indices = np.arange(offset + 1, offset + count + 1)
        ids[regions > 0] = regions[regions > 0] + offset
        components.append((areas, indices))
        offset += count
    blank = Image.new('RGB', mask.size)
    before = random.getstate()
    _, cropped = augment(blank, mask)
    after = random.getstate()
    random.setstate(before)
    _, cropped_ids = augment(blank, Image.fromarray(ids))
    if random.getstate() != after or cropped_ids.size != cropped.size:
        raise ValueError('Geometry is not synchronously reproducible for region IDs')
    kept = np.bincount(np.asarray(cropped_ids).ravel(), minlength=offset + 1)
    visible_ids = cropped_ids.resize((size, size), Image.Resampling.NEAREST)
    visible = np.bincount(np.asarray(visible_ids).ravel(), minlength=offset + 1)
    transformed = np.asarray(cropped.resize((size, size), Image.Resampling.NEAREST))
    pixels = [int((transformed == c).sum()) for c in range(4)]
    result = dict(original_pixel_counts=[int((source == c).sum()) for c in range(4)],
                  original_ignored=int((source == 255).sum()),
                  pixel_counts=pixels, ignored=int((transformed == 255).sum()),
                  crop_area_fraction=cropped.width * cropped.height / source.size,
                  original_regions_by_size={}, transformed_regions_by_size={}, small_retention_counts={})
    for cls, (areas, indices) in enumerate(components, 1):
        name = NAMES[cls - 1]
        normalized = areas / source.size
        small = (normalized >= minimum) & (normalized <= thresholds[cls][0])
        chosen = indices[small]
        original = areas[small]
        actual = kept[chosen]
        result['original_regions_by_size'][name] = bins(areas, source.size, thresholds[cls], minimum)
        result['small_retention_counts'][name] = dict(
            original=int(small.sum()), any_retained=int((actual > 0).sum()),
            fully_retained=int((actual == original).sum()),
            partially_retained=int(((actual > 0) & (actual < original)).sum()),
            lost=int((actual == 0).sum()), visible_after_resize=int((visible[chosen] > 0).sum()))
        regions, count = label(transformed == cls, np.ones((3, 3)))
        post_areas = np.bincount(regions.ravel(), minlength=count + 1)[1:]
        result['transformed_regions_by_size'][name] = bins(post_areas, transformed.size, thresholds[cls], minimum)
    return result


def summarize(records, scales):
    original = np.asarray([row['variants'][str(scales[0])]['original_pixel_counts'] for row in records], dtype=np.int64)
    totals = original.sum(0)
    result = {'original': dict(pixel_counts=totals.tolist(),
        pixel_fractions=(totals/totals.sum()).tolist() if totals.sum() else [None]*4,
        image_presence=(original > 0).sum(0).tolist(),
        ignored=sum(row['variants'][str(scales[0])]['original_ignored'] for row in records))}
    for scale in scales:
        values = [row['variants'][str(scale)] for row in records]
        counts = np.asarray([v['pixel_counts'] for v in values], dtype=np.int64)
        total = counts.sum(0)
        retention = {}
        for name in NAMES:
            keys = values[0]['small_retention_counts'][name]
            totals = {key: sum(v['small_retention_counts'][name][key] for v in values) for key in keys}
            denominator = totals['original']
            retention[name] = dict(**totals, any_retained_fraction=totals['any_retained']/denominator if denominator else None,
                                   fully_retained_fraction=totals['fully_retained']/denominator if denominator else None)
        result[str(scale)] = dict(pixel_counts=total.tolist(),
            pixel_fractions=(total/total.sum()).tolist() if total.sum() else [None]*4,
            image_presence=(counts > 0).sum(0).tolist(), ignored=sum(v['ignored'] for v in values),
            effective_crop_count=sum(v['crop_area_fraction'] < 1 for v in values),
            mean_crop_area_fraction=float(np.mean([v['crop_area_fraction'] for v in values])),
            small_retention=retention,
            original_regions_by_size={name: np.asarray([v['original_regions_by_size'][name] for v in values]).sum(0).tolist() for name in NAMES},
            transformed_regions_by_size={name: np.asarray([v['transformed_regions_by_size'][name] for v in values]).sum(0).tolist() for name in NAMES})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('logs/crop_exposure_cache'))
    parser.add_argument('--samples', type=int, default=512)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-scales', nargs='+', type=float, default=[.8, .5])
    args = parser.parse_args()
    if args.samples < 1 or args.size < 1 or any(not 0 < v <= 1 for v in args.min_scales):
        raise ValueError('Invalid diagnostic sampling or crop configuration')
    sys.path.insert(0, str(args.repo.resolve()))
    from datasets.data import SyntheWorld, read_pairs, choose_pairs
    from scripts.watch_submission import atomic_json
    pairs = read_pairs(args.data_root)['train']
    chosen = choose_pairs(pairs, args.samples, args.seed)
    options = yaml.safe_load(args.config.read_text())['evaluation']
    thresholds, minimum = options['region_thresholds'], options['region_min_area']
    raw_masks, inputs = [], []
    for pair in chosen:
        raw = pair.mask.read_bytes()
        with Image.open(pair.image) as image:
            shape = image.size
        with Image.open(io.BytesIO(raw)) as mask:
            if mask.size != shape:
                raise ValueError('Misaligned training image and mask')
        raw_masks.append(raw)
        inputs.append(dict(id=pair.id, label_sha256=hashlib.sha256(raw).hexdigest(), image_dimensions=list(shape)))
    binding = dict(version=VERSION, manifest_sha256=hashlib.sha256((args.data_root/'pairs.csv').read_bytes()).hexdigest(),
                   selected_training_inputs=inputs, samples=len(chosen), seed=args.seed, size=args.size,
                   min_scales=args.min_scales, thresholds=thresholds, region_min_area=minimum,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   augmentation_sha256=hashlib.sha256(inspect.getsource(SyntheWorld.augment).encode()).hexdigest(),
                   runtime=dict(python=sys.version.split()[0], pillow=PIL.__version__, numpy=np.__version__, scipy=scipy.__version__))
    fingerprint = canonical_hash(binding)
    args.cache.mkdir(parents=True, exist_ok=True)
    cache = args.cache / (fingerprint + '.json')
    if cache.exists():
        payload = json.loads(cache.read_text())
        if payload['binding'] != binding or payload['payload_sha256'] != canonical_hash(payload['result']):
            raise ValueError('Diagnostic cache is inconsistent; preserve and inspect it')
        result = dict(fingerprint=fingerprint, cache_hit=True, cache_path=str(cache), summary=payload['result']['summary'])
        print(json.dumps(result), flush=True)
        return result
    datasets = {scale: SyntheWorld(chosen, args.size, crop_min_scale=scale) for scale in args.min_scales}
    records = []
    for pair, raw in zip(chosen, raw_masks):
        seed = int.from_bytes(hashlib.blake2b(f'{args.seed}:{pair.id}'.encode(), digest_size=8).digest(), 'little')
        with Image.open(io.BytesIO(raw)) as source:
            mask = source.copy()
        variants = {}
        for scale in args.min_scales:
            random.seed(seed)
            variants[str(scale)] = analyze_mask(mask, datasets[scale].augment, args.size, thresholds, minimum)
        records.append(dict(id=pair.id, variants=variants))
    summary = dict(purpose='fixed training-subset geometry simulation, not realized epoch exposure or model scores',
        training_images=len(pairs), selected_images=len(chosen), selected_fraction=len(chosen)/len(pairs),
        repeated_selected_images=0, seed=args.seed, scale_bins=['micro','small','medium','large'],
        region_definition='eight-connected semantic regions, not object instances; Other excluded from small retention',
        retention_definition='any/full/partial/lost use original component pixels before resize; visibility after nearest resize is separate',
        geometry_input='blank RGB with real image dimensions; only geometry and real training masks analyzed',
        variants=summarize(records, args.min_scales))
    result_data = dict(summary=summary, per_image=records)
    atomic_json(cache, dict(fingerprint=fingerprint, binding=binding, result=result_data, payload_sha256=canonical_hash(result_data)))
    result = dict(fingerprint=fingerprint, cache_hit=False, cache_path=str(cache), summary=summary)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    main()
