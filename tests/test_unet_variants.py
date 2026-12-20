from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.runtime import read_config
from experiments.train import train_epoch
from losses.segmentation import segmentation_loss
from losses.shape import shape_target, shape_loss
from models import build_model
from models.hrnet import IBN
from models.unet_variants import SobelPyramid


def config(name):
    return read_config(Path("configs/architecture") / (name + ".yaml"))


def seeded(name):
    torch.manual_seed(42)
    return build_model(config(name))


def test_unet_variants_share_baseline_convolutions():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    baseline = build_model(read_config(Path("configs/baseline.yaml")))
    for run in ("D7", "D9", "D10", "D11"):
        model = seeded(run)
        modules = dict(model.named_modules())
        for key, layer in baseline.named_modules():
            if isinstance(layer, nn.Conv2d):
                assert torch.equal(modules[key].weight, layer.weight), (run, key)
        ibn = {k for k, m in modules.items() if isinstance(m, IBN)}
        expected = {f"encoder.layer{s}.{i}.bn1" for s, count in ((1, 3), (2, 4))
                    for i in range(count)}
        assert ibn == (expected if run == "D7" else set())
        if run == "D9":
            assert [p[0].output_size for p in model.context.paths] == [1, 2, 4]
        if run == "D11":
            x = torch.rand(1, 3, 64, 64)
            with torch.inference_mode():
                torch.testing.assert_close(baseline.eval()(x), model.eval()(x), rtol=0, atol=0)


def test_d8_feature_levels_and_seed():
    d5, d8, extra = seeded("D5"), seeded("D8"), seeded("D8_skip4")
    for key, value in d5.backbone.state_dict().items():
        assert torch.equal(d8.backbone.state_dict()[key], value), key
    shared = d8.state_dict()
    other = extra.state_dict()
    assert set(other) - set(shared) == {"skip4.weight"}
    for key in shared:
        assert torch.equal(shared[key], other[key]), key
    assert d8.skip4 is None
    assert [b.conv1[0].in_channels for b in d8.blocks] == [416, 320, 128, 64, 32]


def test_sobel_gradient_orientation_and_flat_image():
    branch = SobelPyramid()
    x = torch.ones(1, 3, 32, 64)
    assert branch.gradients(x).abs().max() < 1e-6
    x[:, :, :, :32] = 0
    dx, dy, mag = branch.gradients(x).unbind(1)
    assert dx[0, 10, 31] > 0.99
    assert dy.abs().max() < 1e-6
    torch.testing.assert_close(dx, mag, atol=1e-6, rtol=0)
    assert not dict(branch.named_parameters()).keys() & {"luma", "kernels"}


def test_shape_distance_and_void_exclusion():
    target = torch.zeros(1, 9, 10, dtype=torch.long)
    target[:, :, 5:] = 1
    distance, valid = shape_target(target, 2)
    expected = torch.tensor([1., 1., 1., .5, 0., 0., .5, 1., 1., 1.])
    torch.testing.assert_close(distance[0, 0, 4], expected)
    assert valid.all()
    target[0, 4, 2] = 255
    _, valid = shape_target(target, 2)
    assert (~valid).sum() == 25
    logits = torch.randn(1, 1, 9, 10, requires_grad=True)
    shape_loss(logits, target, 2).backward()
    assert logits.grad[~valid].abs().sum() == 0
    assert logits.grad[valid].abs().sum() > 0
    loss = shape_loss(logits, torch.full_like(target, 255), 2)
    assert loss.item() == 0
    assert torch.autograd.grad(loss, logits)[0].abs().sum() == 0


@pytest.mark.parametrize("key,value", [("radius", 0), ("radius", 1.5),
                                       ("weight", float("nan")), ("weight", -1)])
def test_d11_invalid_auxiliary_settings(key, value):
    cfg = config("D11")
    cfg["shape"][key] = value
    with pytest.raises(ValueError):
        build_model(cfg)


def test_ablations_cannot_silently_stack():
    for run in ("D7", "D8", "D8_skip4", "D9", "D10", "D11"):
        cfg = config(run)
        cfg["modules"]["boundary_head"] = True
        with pytest.raises(ValueError):
            build_model(cfg)


def test_d11_train_epoch_reports_unweighted_shape_loss():
    cfg = config("D11")
    model = seeded("D11").train()
    x = torch.rand(2, 3, 64, 64)
    y = torch.zeros(2, 64, 64, dtype=torch.long)
    y[:, :, 32:] = 1
    y[:, :2] = 255
    with torch.no_grad():
        out = model(x)
        main = segmentation_loss(out["logits"], y, cfg["loss"]).item()
        aux = shape_loss(out["shape"], y, cfg["shape"]["radius"]).item()
    diagnostics = {}
    loss = train_epoch(model, [(x, y)], torch.optim.SGD(model.parameters(), lr=1e-4),
                       torch.amp.GradScaler("cuda", enabled=False), cfg,
                       torch.device("cpu"), 1, diagnostics=diagnostics)
    assert diagnostics["train_shape_loss"] == pytest.approx(aux)
    assert loss == pytest.approx(main + cfg["shape"]["weight"] * aux)
    assert model.shape_head.weight.grad.abs().sum() > 0
