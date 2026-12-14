from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.runtime import load_model, read_config, save_checkpoint
from losses.segmentation import segmentation_loss
from models import build_model
from models.hrnet import IBN, IndependentBranches


def config(run):
    return read_config(Path(f"configs/architecture/{run}.yaml"))


@pytest.mark.parametrize("run,variant", [
    ("D1", "standard"), ("D2", "no_exchange"), ("D3", "shallow_ibn"),
])
def test_hrnet_pipeline(run, variant, tmp_path):
    torch.set_num_threads(2)
    cfg = config(run)
    assert cfg["model"]["variant"] == variant
    assert cfg["experiment"]["name"].startswith(run)
    baseline = read_config(Path("configs/baseline.yaml"))
    for section in ("data", "training", "loss", "evaluation", "modules"):
        assert cfg[section] == baseline[section]

    model = build_model(cfg)
    net = model.backbone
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

    x = torch.rand(2, 3, 64, 96)
    y = torch.randint(4, (2, 64, 96))
    y[:, :4] = 255
    scores = model(x)
    assert scores.shape == (2, 4, 64, 96)
    loss = segmentation_loss(scores, y, cfg["loss"])
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    torch.optim.AdamW(model.parameters(), lr=1e-4).step()

    path = tmp_path / "best.pth"
    save_checkpoint(path, {"model": model.state_dict(), "config": cfg, "epoch": 1})
    restored, saved = load_model(path, torch.device("cpu"))
    assert saved == cfg
    with torch.inference_mode():
        torch.testing.assert_close(model.eval()(x), restored(x), rtol=0, atol=0)


def test_shared_convolutions_start_identically():
    def convolutions(run):
        torch.manual_seed(42)
        model = build_model(config(run))
        return {name: m.weight.detach() for name, m in model.named_modules()
                if isinstance(m, nn.Conv2d)}

    d1 = convolutions("D1")
    for run in ("D2", "D3"):
        other = convolutions(run)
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
