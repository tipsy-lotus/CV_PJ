import csv
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from torch.nn import functional as F
from experiments import train_v2
from experiments.runtime import read_config, seed_everything
from experiments.train import train_epoch
from models.unet import build_model
from losses.scale_consistency import stable_pixel_mask, consistency_kl
from experiments.selection import scores, summarize
from scripts.make_mock_data import create


def row(epoch, o, b, t, synthetic):
    return dict(epoch=epoch, val100_other=o, val100_buildings=b, val100_trees=t,
                val100_dice3=(o+b+t)/3, mean_dice=synthetic, dice_other=synthetic,
                dice_buildings=synthetic, dice_trees=synthetic, dice_water=synthetic)


def test_only_primary_selects_and_first_exact_tie_wins():
    rows = [row(1, .5, 1, .5, .5), row(2, 1, 0, 1, 1), row(3, .9, 0, .9, .9)]
    result = summarize(rows, 3)
    assert result["selected"]["epoch"] == 1
    assert all(v["epoch"] == 2 for v in result["diagnostic_peaks"].values())
    assert scores(rows[0]) == pytest.approx(dict(S1=2/3, S2=.6, S3=.8*(2/3)+.1))
    rows[1] = row(2, 1, .0000001, 1, 1)
    assert summarize(rows, 3)["selected"]["epoch"] == 2
    with pytest.raises(ValueError):
        summarize(rows)
    with pytest.raises(ValueError):
        summarize([rows[0], rows[0]], 2)
    for key in ("val100_other", "val100_dice3", "mean_dice", "dice_water"):
        with pytest.raises(ValueError):
            scores({**rows[0], key: float("nan")})


def test_abc_forward_and_gradients():
    seed_everything(42)
    cfg = read_config(Path("configs/ABC1.yaml"))
    model = build_model(cfg)
    assert sum(x.numel() for x in model.parameters()) == 24437333
    batches = []
    model.register_forward_pre_hook(lambda _, args: batches.append(args[0].detach().clone()))
    bn = model.encoder.bn1
    opt = torch.optim.SGD(model.parameters(), lr=1e-4)
    steps = []
    opt.register_step_post_hook(lambda *_: steps.append(1))
    scaler = torch.amp.GradScaler("cuda",enabled=False)
    cfg["scale_consistency"]["probability"] = 1.0
    cfg["fourier"]["probability"] = 1.0
    x = torch.rand(2,3,128,128)
    y = torch.arange(128).view(1,1,128).expand(2,128,128).clone() // 32
    y[:,:3] = 255
    for epoch in (3,6):
        batches.clear()
        stats = {}
        before = bn.num_batches_tracked.item()
        loss = train_epoch(model, [(x,y)], opt, scaler, cfg, torch.device("cpu"),
                           epoch, diagnostics=stats)
        assert math.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert bn.num_batches_tracked.item() == before+1 and bn.track_running_stats
        assert model.boundary_head.weight.grad.abs().sum()>0
        assert any(g.gain.grad.abs().sum()>0 for g in model.skip_gates)
        assert not torch.equal(x, batches[0])
        if epoch==3:
            assert len(batches)==1 and stats["train_weighted_scale_kl"]==0
        else:
            assert len(batches)==2 and stats["auxiliary_batches"]==1
            assert stats["train_weighted_scale_kl"]>0 and stats["scale_weight"]==.1
            torch.testing.assert_close(batches[1],F.interpolate(batches[0],size=96,mode="bilinear",align_corners=False))

    assert len(steps)==2
    with torch.inference_mode():
        assert model.eval()(x).shape==(2,4,128,128)


def test_control_changes_only_scale_gate_and_name():
    abc = read_config(Path("configs/ABC1.yaml"))
    control = read_config(Path("configs/AB_control.yaml"))
    assert abc["scale_consistency"]["enabled"] is True
    assert control["scale_consistency"]["enabled"] is False
    abc["experiment"]["name"] = control["experiment"]["name"]
    abc["scale_consistency"]["enabled"] = False
    assert abc == control


def test_kl_excludes_boundaries_void_and_teacher_gradients():
    y = torch.zeros(1, 12, 12, dtype=torch.long)
    y[:, :, 6:] = 1
    y[:, 1, 1] = 255
    mask = stable_pixel_mask(y, 2)
    assert not mask[:, :, 4:8].any() and not mask[:, :4, :4].any()
    assert mask[:, -1, -1].all()
    teacher, student = (torch.randn(1, 4, 12, 12, requires_grad=True) for _ in range(2))
    consistency_kl(teacher, student, mask).backward()
    assert teacher.grad is None
    assert student.grad.abs().sum() > 0
    assert not student.grad.masked_select(~mask[:, None]).any()


def test_abc_resume_and_selection(monkeypatch, tmp_path):
    data = tmp_path / "data"
    create(data)
    out = tmp_path / "out"
    cfg = read_config(Path("configs/ABC1.yaml"))
    cfg["training"]["workers"] = 0
    cfg["data"]["size"] = 128
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="split"):
        train_v2.run(cfg, data, data, out, device)
    monkeypatch.setattr(train_v2, "SYNTHETIC_SHA", hashlib.sha256((data/"pairs.csv").read_bytes()).hexdigest())

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 5, 1)

        def forward(self, x):
            z = self.conv(x)
            return {"logits": z[:, :4], "boundary": z[:, 4:]} if self.training else z[:, :4]

    class MockValidation:
        def evaluate(self, model, config, device):
            return dict(val100_other=.5, val100_buildings=.5, val100_trees=.5, val100_dice3=.5)

    monkeypatch.setattr(train_v2, "build_model", lambda cfg: Tiny())
    monkeypatch.setattr(train_v2, "RealValidation", lambda *args: MockValidation())
    train_v2.run(cfg, data, data, out, device, stop_after=5)
    assert not (out/"final_results.json").exists()
    train_v2.run(cfg, data, data, out, device, resume=True)
    result = json.loads((out/"final_results.json").read_text(encoding="utf-8"))
    assert result["best_epoch"] == result["selected"]["epoch"] == 1
    assert result["selection_metric"] == "S1"
    best = torch.load(out/result["checkpoint"], weights_only=True)
    assert best["epoch"] == 1 and best["S1"] == .5
    assert len(list((out/"epoch_checkpoints").glob("*.pth"))) == 8
    with (out/"metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert sum(int(r["auxiliary_batches"]) for r in rows) > 0
    assert summarize(rows)["selected"] == result["selected"]
