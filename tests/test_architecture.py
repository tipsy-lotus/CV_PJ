from pathlib import Path

import pytest
import torch

from experiments.runtime import evaluate, load_model, read_config, save_checkpoint
from losses.segmentation import segmentation_loss
from models import build_model
from models.hrnet import PrototypeHead
from models.segnext import MSCABlock, SpatialNMF


@pytest.mark.parametrize("run", [
    "D1", "D2", "D3", "D4", "D4_single", "D5", "D6",
    "D7", "D8", "D8_skip4", "D9", "D10", "D11",
])
def test_architecture_pipeline(run, tmp_path):
    torch.set_num_threads(2)
    cfg = read_config(Path(f"configs/architecture/{run}.yaml"))
    assert cfg["experiment"]["name"].startswith(run + "_")
    baseline = read_config(Path("configs/baseline.yaml"))
    for section in ("data", "training", "loss", "evaluation", "modules"):
        assert cfg[section] == baseline[section]

    model = build_model(cfg)
    if run == "D5":
        assert [sum(isinstance(m, MSCABlock) for m in stage)
                for stage in model.backbone.stages] == [3, 3, 5, 2]
        assert model.decoder.hamburger[2].eval_basis.shape == (1, 256, 16)
    elif run == "D6":
        assert model.name == "segformer-mit_b1"
        assert list(model.encoder.out_channels[-4:]) == [64, 128, 320, 512]

    x = torch.rand(2, 3, 64, 96)
    y = torch.randint(4, (2, 64, 96))
    y[:, :4] = 255
    output = model(x)
    scores = output["logits"] if run == "D11" else output
    assert scores.shape == (2, 4, 64, 96)
    loss = segmentation_loss(scores, y, cfg["loss"])
    if run == "D11":
        from losses.shape import shape_loss
        assert output["shape"].shape == (2, 1, 64, 96)
        loss += cfg["shape"]["weight"] * shape_loss(output["shape"], y, cfg["shape"]["radius"])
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
        pred = model.eval()(x)
        torch.testing.assert_close(pred, restored(x), rtol=0, atol=0)
        if run.startswith("D4"):
            logits, other = restored(x, return_other=True)
            torch.testing.assert_close(logits, pred, rtol=0, atol=0)
            results = evaluate(restored, [(x, y)], cfg, torch.device("cpu"),
                               report_present_dice=True)
            # All four classes are present in this batch.
            assert results["present_mean_dice"] == pytest.approx(results["mean_dice"])
            counts = results["other_prototype_hits"]
            assert len(counts) == other.size(1)
            assert sum(counts) == int((y == 0).sum())


def test_duplicate_prototypes_do_not_inflate_other_score():
    torch.manual_seed(42)
    single = PrototypeHead(8, 1)
    torch.manual_seed(42)
    multi = PrototypeHead(8, 4)
    with torch.no_grad():
        assert torch.equal(single.project.weight, multi.project.weight)
        assert torch.equal(single.prototypes, multi.prototypes[[0, 4, 5, 6]])
        multi.prototypes[1:4].copy_(single.prototypes[:1])
        x = torch.rand(2, 8, 8, 8)
        torch.testing.assert_close(single(x), multi(x))


def test_nmf_eval_is_independent_of_batch_and_does_not_update_basis():
    nmf = SpatialNMF(16, rank=4).eval()
    initial = nmf.eval_basis.clone()
    x = torch.rand(2, 16, 4, 6)
    torch.testing.assert_close(nmf(x)[:1], nmf(x[:1]))
    assert torch.equal(nmf.eval_basis, initial)
    assert torch.count_nonzero(nmf(torch.zeros_like(x))) == 0


@pytest.mark.parametrize("run", ["D4", "D5", "D6", "D7", "D8", "D8_skip4", "D9", "D10", "D11"])
def test_new_models_reject_pretrained_settings(run):
    cfg = read_config(Path(f"configs/architecture/{run}.yaml"))
    cfg["model"]["encoder_weights"] = "imagenet"
    with pytest.raises(ValueError):
        build_model(cfg)
