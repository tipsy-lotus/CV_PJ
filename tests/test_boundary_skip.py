from pathlib import Path

import torch

from experiments.runtime import load_model, read_config
from losses.boundary import boundary_loss
from losses.segmentation import segmentation_loss
from models.boundary_skip import BoundarySkipGate, shallow_boundary_cue
from models.unet import build_model


def test_edge_gate_is_local_and_initially_identity():
    feat = torch.zeros(1, 4, 8, 8)
    feat[..., 4:] = 1
    cue = shallow_boundary_cue(feat)
    assert torch.count_nonzero(cue[..., :3]) == 0
    assert (cue[..., 3:5] > 0).all()
    gate = BoundarySkipGate(4)
    skip = torch.ones_like(feat)
    torch.testing.assert_close(gate(skip, cue), skip, rtol=0, atol=0)
    with torch.no_grad():
        gate.gain.fill_(1)
    assert (gate(skip, cue)[..., 3:5] > 1).all()
    assert (gate(skip, cue)[..., :3] == 1).all()


def test_bgsf_ablation_checkpoint_and_gradients(tmp_path):
    torch.set_num_threads(2)
    b = read_config(Path("configs/ablations/B.yaml"))
    cfg = read_config(Path("configs/ablations/B_BGSF.yaml"))
    change = read_config(Path("configs/ablations/B.yaml"))
    change["experiment"]["name"] = "unet_B_BGSF"
    change["modules"]["boundary_guided_skip"] = True
    assert cfg == change
    torch.manual_seed(42)
    old = build_model(b).eval()
    torch.manual_seed(42)
    guided = build_model(cfg).eval()
    x = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        torch.testing.assert_close(guided(x), old(x), rtol=0, atol=0)
    y = torch.randint(0, 4, (2, 64, 96))
    y[:, :8, :8] = 255
    guided.train()
    out = guided(x)
    assert out["logits"].shape == (2, 4, 64, 96)
    assert out["boundary"].shape == (2, 1, 64, 96)
    loss = segmentation_loss(out["logits"], y, cfg["loss"]) + (
        cfg["loss"]["boundary_weight"] * boundary_loss(out["boundary"], y)
    )
    assert torch.isfinite(loss)
    loss.backward()
    for g in guided.skip_gates:
        assert torch.isfinite(g.gain.grad).all()
        assert torch.count_nonzero(g.gain.grad)
    torch.optim.AdamW(guided.parameters()).step()
    guided.eval()
    p = tmp_path / "best.pth"
    torch.save({"model": guided.state_dict(), "config": cfg}, p)
    restored, _ = load_model(p, torch.device("cpu"))
    with torch.no_grad():
        torch.testing.assert_close(restored(x), guided(x), rtol=0, atol=0)
