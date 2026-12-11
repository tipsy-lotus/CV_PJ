import copy
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from datasets.data import SyntheWorld
from datasets.target_crop import TargetCropPolicy, RetainingCropDataset, build_training_dataset
from experiments.config import validate_config
from experiments.runtime import read_config
from scripts.upload_finished_submission import validate_research_config

THRESHOLDS = [None, [.125, .5], [.125, .5], [.125, .5]]


def policy(tmp_path, probability=1, attempts=8):
    return TargetCropPolicy(tmp_path, '0'*64, THRESHOLDS, 1/256, probability, attempts)


def sample():
    a = np.zeros((16, 16), dtype=np.uint8)
    a[:3, :3] = 1
    a[5, 5] = a[6, 6] = 2
    a[10:] = 3
    a[3:5, 8:10] = 255
    return a


def test_only_small_foreground_and_eight_connectivity_are_cached(tmp_path):
    p = policy(tmp_path);a = sample();mask = Image.fromarray(a)
    boxes, hit = p.candidates(mask)
    assert not hit and boxes == [[0, 0, 3, 3, 1, 9], [5, 5, 7, 7, 2, 2]]
    assert p.candidates(mask) == (boxes, True)
    changed = a.copy();changed[0, 0] = 0
    assert p.candidates(Image.fromarray(changed))[1] is False
    assert len(list(tmp_path.glob('*.json'))) == 2
    cached = next(tmp_path.glob('*.json'));v = json.loads(cached.read_text());v['boxes'] = []
    cached.write_text(json.dumps(v))
    for candidate in [mask, Image.fromarray(changed)]:
        try:p.candidates(candidate)
        except ValueError as e:
            assert 'corrupted' in str(e)
            break
    else:pytest.fail('Corrupt cache must be rejected')


def test_guided_boxes_keep_complete_target_inside_image(tmp_path):
    p = policy(tmp_path);mask = Image.fromarray(sample())
    for seed in range(64):
        random.seed(seed);box, meta = p.draw(mask, .5)
        x0, y0, x1, y1, cls, area = meta['target']
        assert 0 <= box[0] <= x0 < x1 <= box[2] <= 16
        assert 0 <= box[1] <= y0 < y1 <= box[3] <= 16
        assert meta['mode'] == 'guided' and meta['attempts'] <= 8


def test_no_target_uses_uniform_crop_and_infeasible_target_keeps_full_image(tmp_path, monkeypatch):
    p = policy(tmp_path, attempts=3)
    assert p.draw(Image.fromarray(np.zeros((16, 16), dtype=np.uint8)), .5)[1]['mode'] == 'no_target_uniform'
    assert p.draw(Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)), .5)[1]['mode'] == 'no_target_uniform'
    a = np.zeros((16, 16), dtype=np.uint8);np.fill_diagonal(a, 1)
    monkeypatch.setattr(random, 'uniform', lambda *_: .5)
    box, meta = p.draw(Image.fromarray(a), .5)
    assert box == (0, 0, 16, 16) and meta['mode'] == 'infeasible_full_image' and meta['attempts'] == 3


def test_crop_and_flips_are_synchronous_and_zero_probability_is_legacy(tmp_path):
    a = sample();mask = Image.fromarray(a);rgb = Image.fromarray(np.repeat(a[:, :, None], 3, 2))
    base = SyntheWorld([], 512, crop_min_scale=.5)
    active = RetainingCropDataset([], 512, crop_min_scale=.5, policy=policy(tmp_path/'active'))
    off = RetainingCropDataset([], 512, crop_min_scale=.5, policy=policy(tmp_path/'off', probability=0))
    for seed in range(32):
        random.seed(seed);x, y = active.augment(rgb, mask)
        np.testing.assert_array_equal(np.asarray(x)[:, :, 0], np.asarray(y))
        random.seed(seed);expected = base.augment(rgb, mask);state = random.getstate()
        random.seed(seed);actual = off.augment(rgb, mask)
        assert random.getstate() == state
        for left, right in zip(expected, actual):np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def test_baseline_factory_is_unchanged_and_c6_configuration_is_independent(tmp_path):
    baseline = read_config(Path('configs/baseline.yaml'));saved = copy.deepcopy(baseline)
    assert type(build_training_dataset([], baseline)) is SyntheWorld and baseline == saved
    config = read_config(Path('configs/class_scale/C6_target_retention_formal.yaml'))
    assert not any(config['modules'].values()) and config['data']['crop_min_scale'] == .5
    validate_research_config(config)
    config['data']['manifest_sha256'] = '0'*64
    config['target_crop']['cache'] = str(tmp_path/'factory')
    assert isinstance(build_training_dataset([], config), RetainingCropDataset)
    for key, value in [('guided_probability', float('nan')), ('max_attempts', True), ('enabled', 'yes')]:
        changed = copy.deepcopy(config);changed['target_crop'][key] = value
        with pytest.raises(ValueError):validate_config(changed)


def test_disabled_target_guidance_cannot_authorize_baseline_repeat():
    config = read_config(Path('configs/class_scale/C6_target_retention_formal.yaml'))
    config['data']['crop_min_scale'] = .8
    config['target_crop']['guided_probability'] = 0
    with pytest.raises(ValueError, match='Baseline repetition'):validate_research_config(config)
