from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.runtime import read_config
from models import build_model
from models.hrnet import IBN, IndependentBranches


def config(run):
    return read_config(Path(f"configs/architecture/{run}.yaml"))


@pytest.mark.parametrize("run,variant", [
    ("D1", "standard"), ("D2", "no_exchange"), ("D3", "shallow_ibn"),
    ("D4", "multi_prototype"), ("D4_single", "single_prototype"),
])
def test_hrnet_structure(run, variant):
    torch.set_num_threads(2)
    cfg = config(run)
    assert cfg["model"]["variant"] == variant
    assert cfg["experiment"]["name"].startswith(run)

    model = build_model(cfg)
    net = model.backbone
    if run.startswith("D4"):
        assert model.classifier.project.in_channels == 270
        assert model.classifier.other_count == (4 if run == "D4" else 1)
    else:
        assert model.classifier.in_channels == 270
    stages = (net.stage2, net.stage3, net.stage4)
    assert [len(stage) for stage in stages] == [1, 4, 3]
    for stage in stages:
        for module in stage:
            assert isinstance(module, IndependentBranches) == (run == "D2")
            assert hasattr(module, "fuse_layers") == (run != "D2")
    ibn_names = {name for name, m in net.named_modules() if isinstance(m, IBN)}
    expected = {f"layer1.{i}.bn1" for i in range(4)}
    expected |= {f"stage2.0.branches.{j}.{i}.bn1" for j in range(2) for i in range(4)}
    assert ibn_names == (expected if run == "D3" else set())


def test_shared_convolutions_start_identically():
    def convolutions(run):
        torch.manual_seed(42)
        model = build_model(config(run))
        return {name: m.weight.detach() for name, m in model.named_modules()
                if isinstance(m, nn.Conv2d)}

    d1 = convolutions("D1")
    for run in ("D2", "D3", "D4", "D4_single"):
        other = convolutions(run)
        if run.startswith("D4"):
            assert set(other) - set(d1) == {"classifier.project"}
            for key in d1.keys() - {"classifier"}:
                assert torch.equal(other[key], d1[key]), key
            continue
        assert set(other) == {k for k in d1 if run != "D2" or "fuse_layers" not in k}
        for key, weight in other.items():
            assert torch.equal(weight, d1[key]), key


def test_ibn_uses_per_image_statistics_on_first_half_only():
    norm = IBN(4).train()
    x = torch.arange(32, dtype=torch.float32).reshape(2, 4, 2, 2)
    out = norm(x)
    torch.testing.assert_close(out[0, :2], out[1, :2])
    assert not torch.allclose(out[0, 2:], out[1, 2:])


@pytest.mark.parametrize("section,key,value", [
    ("model", "pretrained", True),
    ("model", "variant", "typo"),
    ("modules", "boundary_head", True),
])
def test_invalid_ablations_rejected(section, key, value):
    cfg = config("D1")
    cfg[section][key] = value
    with pytest.raises(ValueError):
        build_model(cfg)
