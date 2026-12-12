import copy
from pathlib import Path
import pytest
import torch
from torch import nn
from experiments.config import validate_config
from experiments.runtime import read_config
from experiments.scale_consistency import ScaleConsistency
from losses.scale_consistency import supervised_scale_ce
from scripts.upload_finished_submission import validate_research_config


def test_aux_ce_uses_gt_not_teacher_and_ignores_255():
    x=torch.randn(1,4,8,8,requires_grad=True)
    target=torch.zeros(1,8,8,dtype=torch.long);target[:,:2]=255
    loss=supervised_scale_ce(x,target,0)
    expected=torch.nn.functional.cross_entropy(x[:,:,2:],target[:,2:])
    assert torch.allclose(loss,expected)
    loss.backward();assert x.grad[:,:,:2].count_nonzero()==0
    empty=supervised_scale_ce(x,torch.full_like(target,255));assert empty.item()==0


def test_c10_branch_updates_shared_model_not_main_teacher():
    c=read_config(Path('configs/class_scale/C10_scale_supervision_formal.yaml'))
    c['scale_consistency']['probability']=1.
    model=nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.BatchNorm2d(4)).train()
    x=torch.rand(2,3,96,96);gt=torch.zeros(2,96,96,dtype=torch.long)
    teacher=torch.randn(2,4,96,96,requires_grad=True)
    before={k:v.clone() for k,v in model.state_dict().items() if 'running' in k or 'tracked' in k}
    view=ScaleConsistency(c,6);loss=view.loss(model,x,gt,teacher,False)
    loss.backward();assert teacher.grad is None
    assert model[0].weight.grad.abs().sum()>0
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert view.stats['objective']=='supervised_ce' and view.stats['auxiliary_batches']==1


def test_formal_configs_and_upload_guards():
    for method in ('C1_weighted_ce','C2_class_sampling','C4_csas','C10_scale_supervision'):
        c=read_config(Path('configs/class_scale/'+method+'_formal.yaml'))
        validate_config(c);validate_research_config(c)
        assert c['training']['epochs']==40 and c['training']['workers']==4
        assert c['training']['batch_size']==8 and c['training']['amp']


def test_unknown_objective_rejected_and_old_default_unchanged():
    c=read_config(Path('configs/class_scale/C8_scale_consistency_local.yaml'))
    explicit=copy.deepcopy(c);explicit['scale_consistency']['objective']='kl'
    x=torch.randn(1,4,96,96);im=torch.rand(1,3,96,96);gt=torch.zeros(1,96,96,dtype=torch.long)
    c['scale_consistency']['probability']=1.;explicit['scale_consistency']['probability']=1.
    model=nn.Conv2d(3,4,3,padding=1)
    assert torch.equal(ScaleConsistency(c,6).loss(model,im,gt,x,False),ScaleConsistency(explicit,6).loss(model,im,gt,x,False))
    explicit['scale_consistency']['objective']='invalid'
    with pytest.raises(ValueError):validate_config(explicit)
