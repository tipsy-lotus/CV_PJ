import copy
import torch
import pytest
import segmentation_models_pytorch as smp
from pathlib import Path
from models.unet import build_model
from models.domain import MixStyle
from experiments.runtime import read_config, save_checkpoint, load_model
from metrics.segmentation import SegmentationMetrics
from losses.segmentation import segmentation_loss
from losses.boundary import boundary_loss
from datasets.data import read_pairs, SyntheWorld
from scripts.make_mock_data import create

def config(): return read_config(Path('configs/baseline.yaml'))

def test_shared_model_factory_preserves_cluster_pairing():
    from models import build_model as shared_build_model
    cfg = read_config(Path("configs/ablations/A_mixstyle_c2_c3_cross.yaml"))
    assert build_model is shared_build_model
    model = shared_build_model(cfg)
    assert model.mixstyle.selected_clusters == [2, 3]
    assert model.mixstyle.cross_cluster is True

def test_baseline_equivalence():
    torch.manual_seed(42); expected=smp.Unet(encoder_name='resnet34',encoder_weights=None,classes=4).eval()
    torch.manual_seed(42); actual=build_model(config()).eval()
    x=torch.randn(2,3,64,64)
    with torch.no_grad():
        torch.testing.assert_close(expected(x),actual(x),rtol=0,atol=0)

@pytest.mark.parametrize('flags',[[],['color_jitter','mixstyle'],['boundary_head'],['class_aware_sampling'],['mixstyle','boundary_head','class_aware_sampling']])
def test_forward_backward_checkpoint(tmp_path,flags):
    torch.set_num_threads(2)
    cfg=config()
    for flag in flags: cfg['modules'][flag]=True
    create(tmp_path/'data');ds=SyntheWorld(read_pairs(tmp_path/'data')['train'],64)
    x=torch.stack([ds[0][0],ds[1][0]]); y=torch.stack([ds[0][1],ds[1][1]])
    model=build_model(cfg).train(); optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
    out=model(x); logits=out['logits'] if isinstance(out,dict) else out
    assert logits.shape==(2,4,64,64)
    loss=segmentation_loss(logits,y,cfg['loss'])
    if isinstance(out,dict):loss+=.1*boundary_loss(out['boundary'],y)
    assert torch.isfinite(loss);loss.backward();optimizer.step()
    p=tmp_path/'best.pth';save_checkpoint(p,{'model':model.state_dict(),'config':cfg,'epoch':1})
    restored,_=load_model(p,torch.device('cpu'));model.eval()
    with torch.no_grad():torch.testing.assert_close(model(x),restored(x),rtol=0,atol=0)

def test_mixstyle_cluster_donors():
    cluster_ids = torch.tensor([2, 2, 3, 3, 1, 4])
    layer = MixStyle(probability=1.0, selected_clusters=(2, 3), cross_cluster=True)
    donors, eligible = layer._cluster_donors(cluster_ids, cluster_ids.device)
    assert eligible.tolist() == [True, True, True, True, False, False]
    assert cluster_ids[donors[eligible]].tolist() == [3, 3, 2, 2]

    control = MixStyle(probability=1.0, selected_clusters=(2, 3))
    donors, control_eligible = control._cluster_donors(cluster_ids, cluster_ids.device)
    assert torch.equal(control_eligible, eligible)
    assert (donors[eligible] < 4).all() and (donors[eligible] != torch.arange(4)).all()

    features = torch.randn(len(cluster_ids), 3, 4, 4)
    torch.testing.assert_close(layer(features, cluster_ids)[~eligible], features[~eligible], rtol=0, atol=0)
    only_one_cluster = torch.tensor([2, 2, 2, 2, 1, 4])
    for variant in (layer, control):
        torch.testing.assert_close(variant(features, only_one_cluster), features, rtol=0, atol=0)
        torch.testing.assert_close(variant.eval()(features), features, rtol=0, atol=0)


def test_metrics_ignore_and_global():
    metric=SegmentationMetrics('cpu',2)
    metric.update(torch.tensor([[[0,1,0,3,2]]]),torch.tensor([[[0,1,2,3,255]]]))
    r=metric.compute()
    assert r['mean_dice']==pytest.approx((2/3+1+0+1)/4)
    assert r['miou']==pytest.approx((.5+1+0+1)/4)
    assert r['pixel_accuracy']==.75

def test_ignored_loss_and_boundary():
    y=torch.full((2,64,64),255);x=torch.randn(2,4,64,64,requires_grad=True)
    loss=segmentation_loss(x,y,config()['loss']); assert loss==0;loss.backward()
    edge=torch.randn(2,1,64,64,requires_grad=True)
    value=boundary_loss(edge,y);assert value==0;value.backward()

def test_todo_rejected(tmp_path):
    p=tmp_path/'todo.yaml';p.write_text('modules:\n  csas: true\n')
    with pytest.raises(NotImplementedError):read_config(p)
