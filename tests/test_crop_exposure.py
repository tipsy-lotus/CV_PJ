import csv
import json
import sys

import numpy as np
from PIL import Image
import pytest
import yaml

from scripts.analyze_crop_exposure import analyze_mask, main

THRESHOLDS = [None, [.125, .5], [.125, .5], [.125, .5]]


def test_retention_distinguishes_full_partial_lost_and_excludes_other():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:2, :2] = 1
    mask[:2, 6:] = 2
    mask[5:7, 2:6] = 3

    def left_half(image, labels):
        return image.crop((0, 0, 4, 8)), labels.crop((0, 0, 4, 8))

    result = analyze_mask(Image.fromarray(mask), left_half, 8, THRESHOLDS, 1/64)
    counts = result['small_retention_counts']
    assert set(counts) == {'buildings', 'water', 'trees'}
    assert counts['buildings']['fully_retained'] == 1
    assert counts['water']['lost'] == 1 and counts['water']['visible_after_resize'] == 0
    assert counts['trees']['partially_retained'] == 1 and counts['trees']['fully_retained'] == 0
    assert result['pixel_counts'] == [48, 8, 0, 8]
    assert result['original_pixel_counts'] == [48, 4, 4, 8]


def test_diagonal_pixels_are_one_semantic_region_and_ignore_is_preserved():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[0, 0] = mask[1, 1] = 1
    mask[7, 7] = 255
    result = analyze_mask(Image.fromarray(mask), lambda image, labels: (image, labels), 8, THRESHOLDS, 1/64)
    assert result['original_regions_by_size']['buildings'] == [0, 1, 0, 0]
    assert result['small_retention_counts']['buildings']['original'] == 1
    assert result['ignored'] == 1 and sum(result['pixel_counts']) == 63


def test_cache_binds_training_label_contents_and_never_reads_validation_labels(tmp_path, monkeypatch):
    Image.new('RGB', (8, 8)).save(tmp_path / 'train.png')
    mask = np.zeros((8, 8), dtype=np.uint8);mask[:2, :2] = 1
    Image.fromarray(mask).save(tmp_path / 'mask.png')
    with (tmp_path / 'pairs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream);writer.writerow(['id', 'split', 'image', 'mask'])
        writer.writerow(['t', 'train', 'train.png', 'mask.png'])
        writer.writerow(['v', 'validation', 'missing_validation.png', 'missing_validation_mask.png'])
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(dict(evaluation=dict(region_thresholds=THRESHOLDS, region_min_area=1/64))))
    monkeypatch.setattr(sys, 'argv', ['diagnose', '--data-root', str(tmp_path), '--config', str(config),
                                     '--cache', str(tmp_path / 'cache'), '--samples', '1', '--size', '8'])
    first = main();second = main()
    assert first['fingerprint'] == second['fingerprint'] and second['cache_hit']
    mask[5, 5] = 2;Image.fromarray(mask).save(tmp_path / 'mask.png')
    third = main()
    assert third['fingerprint'] != first['fingerprint'] and not third['cache_hit']
    assert len(list((tmp_path / 'cache').glob('*.json'))) == 2
    path = tmp_path / 'cache' / (third['fingerprint'] + '.json')
    damaged = json.loads(path.read_text());damaged['result']['summary']['selected_images'] = 999
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError):
        main()
