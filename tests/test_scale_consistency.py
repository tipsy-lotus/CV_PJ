import copy
import random
from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.config import validate_config
from experiments.runtime import read_config
from experiments.scale_consistency import ScaleConsistency, enabled
from experiments.train import train_epoch
from losses.scale_consistency import (
    batch_stats_without_running_updates, consistency_kl, stable_pixel_mask,
)
from losses.segmentation import segmentation_loss
from scripts.upload_finished_submission import validate_research_config


def config():
    return read_config(Path('configs/class_scale/C8_scale_consistency_local.yaml'))


def tiny_model():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4))


def test_kl_detaches_teacher_and_uses_only_valid_stable_pixels():
    teacher = torch.randn(2, 4, 8, 8, requires_grad=True)
    student = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = torch.zeros(2, 8, 8, dtype=torch.long)
    target[:, :2] = 255
    loss = consistency_kl(teacher, student, target, radius=0)
    loss.backward()
    assert teacher.grad is None and torch.isfinite(student.grad).all()
    assert student.grad[:, :, :2].count_nonzero() == 0
    assert student.grad[:, :, 2:].abs().sum() > 0
    identical = teacher.detach().clone().requires_grad_()
    assert consistency_kl(teacher, identical, target, radius=0).item() < 1e-6
    ignored = torch.full_like(target, 255)
    empty = consistency_kl(teacher, student, ignored)
    assert empty.item() == 0 and torch.isfinite(empty)


def test_boundary_mask_protects_thin_labels_and_ignore_neighbors():
    target = torch.zeros(1, 12, 12, dtype=torch.long)
    target[:, 5:7, 5:7] = 1
    target[:, 1, 1] = 255
    before = target.clone()
    mask = stable_pixel_mask(target, 1)
    assert not mask[:, 5:7, 5:7].any()
    assert not mask[:, :3, :3].any()
    assert mask[:, 11, 11].all()
    assert torch.equal(target, before)


def test_auxiliary_bn_does_not_change_running_buffers_and_restores_on_error():
    model = tiny_model().train()
    model(torch.rand(2, 3, 32, 32))
    before = {k:v.clone() for k,v in model.state_dict().items()}
    with batch_stats_without_running_updates(model):
        model(torch.rand(2, 3, 16, 16))
    for name, value in before.items():
        assert torch.equal(value, model.state_dict()[name])
    assert model[1].track_running_stats and model.training
    with pytest.raises(RuntimeError):
        with batch_stats_without_running_updates(model):
            raise RuntimeError('simulated auxiliary failure')
    assert model[1].track_running_stats


@pytest.mark.parametrize('mode', ['absent', 'disabled', 'zero_probability', 'zero_weight', 'identity'])
def test_disabled_training_matches_original_loss_gradients_weights_and_rng(mode):
    torch.set_num_threads(1)
    cfg = config()
    if mode == 'absent':
        cfg.pop('scale_consistency')
    elif mode == 'disabled':
        cfg['scale_consistency']['enabled'] = False
    elif mode == 'zero_probability':
        cfg['scale_consistency']['probability'] = 0
    elif mode == 'zero_weight':
        cfg['scale_consistency']['weight'] = 0
    else:
        cfg['scale_consistency']['scale'] = 1
    assert not enabled(cfg)
    model = tiny_model()
    expected = copy.deepcopy(model)
    images = torch.rand(2, 3, 32, 32)
    target = torch.randint(0, 4, (2, 32, 32))
    target[:, 0] = 255
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    ref = torch.optim.AdamW(expected.parameters(), lr=.001)
    rng, py_rng = torch.get_rng_state(), random.getstate()
    expected.train(); ref.zero_grad(set_to_none=True)
    original = segmentation_loss(expected(images), target, cfg['loss'])
    original.backward(); ref.step()
    after_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    actual = train_epoch(model, [(images, target)], opt, scaler, cfg, torch.device('cpu'), 6)
    assert actual == original.item()
    assert torch.equal(torch.get_rng_state(), after_rng) and random.getstate() == py_rng
    for name, value in expected.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])
    for a,b in zip(expected.parameters(), model.parameters()):
        assert torch.equal(a.grad, b.grad)


def test_active_training_updates_once_and_keeps_original_gt_and_bn_count():
    torch.set_num_threads(1)
    cfg = config(); cfg['scale_consistency'].update(probability=1., scale=.5)
    model = tiny_model(); images = torch.rand(2, 3, 64, 64)
    target = torch.zeros(2, 64, 64, dtype=torch.long);target[:, :, 32:] = 1;target[:, 0] = 255
    original = target.clone(); before = model[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    diagnostics = {}
    result = train_epoch(model, [(images, target)], optimizer,
                         torch.amp.GradScaler('cuda', enabled=False), cfg, torch.device('cpu'), 6,
                         diagnostics=diagnostics)
    assert result > 0 and diagnostics['auxiliary_batches'] == 1
    assert diagnostics['native_sizes'] == [[32, 32]]
    assert diagnostics['main_images'] == 2 and diagnostics['auxiliary_images'] == 2
    assert diagnostics['optimizer_step_attempts'] == 1
    assert model[1].num_batches_tracked.item() == 1
    assert all(state['step'].item() == 1 for state in optimizer.state.values())
    assert not torch.equal(before, model[0].weight)
    assert torch.equal(target, original)
    assert abs(result - diagnostics['main_loss'] - diagnostics['weighted_auxiliary_loss']) < 1e-6


def test_epoch_schedule_and_private_gate_reproduce_without_consuming_global_rng():
    cfg = config(); options = cfg['scale_consistency'];options['scale'] = .5
    assert ScaleConsistency(cfg, 3).weight == 0
    assert ScaleConsistency(cfg, 4).weight == pytest.approx(.1/3)
    assert ScaleConsistency(cfg, 6).weight == pytest.approx(.1)
    model = tiny_model().train();images = torch.rand(2, 3, 64, 64)
    target = torch.zeros(2, 64, 64, dtype=torch.long);teacher = model(images)
    rng, py_rng = torch.get_rng_state(), random.getstate()
    first, second = ScaleConsistency(cfg, 6), ScaleConsistency(cfg, 6)
    a = [first.loss(model, images, target, teacher, False) is not None for _ in range(16)]
    b = [second.loss(model, images, target, teacher, False) is not None for _ in range(16)]
    assert a == b and any(a) and not all(a)
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == py_rng


@pytest.mark.parametrize('key,value', [('enabled',1), ('probability',float('nan')),
    ('weight',2), ('scale',0), ('scale',.999), ('warmup_epochs',-1),
    ('warmup_epochs',40), ('ramp_epochs',0), ('boundary_radius',-1)])
def test_invalid_configuration_rejected(key, value):
    cfg = config(); cfg['scale_consistency'][key] = value
    with pytest.raises(ValueError): validate_config(cfg)


def test_independent_configs_and_uploader_accept_only_active_c_methods():
    c8 = config(); validate_research_config(c8)
    for name,value in [('probability',0),('weight',0),('scale',1)]:
        changed = copy.deepcopy(c8);changed['scale_consistency'][name] = value
        with pytest.raises(ValueError, match='Baseline repetition'): validate_research_config(changed)
    for flag in ('weighted_ce','mixstyle','boundary_head'):
        changed = copy.deepcopy(c8);changed['modules'][flag] = True
        with pytest.raises(ValueError): validate_config(changed)
    c6 = read_config(Path('configs/class_scale/C6_target_retention_formal.yaml'))
    c9 = read_config(Path('configs/class_scale/C9_target_retention_mild_formal.yaml'))
    validate_research_config(c9)
    normalized = copy.deepcopy(c9)
    normalized['experiment'] = c6['experiment']
    normalized['data']['crop_min_scale'] = .5
    normalized['training'].pop('record_diagnostics')
    assert normalized == c6
