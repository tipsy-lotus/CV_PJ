import pytest
import yaml
import csv
import os
import subprocess
import sys
import torch
from pathlib import Path
from scripts.make_mock_data import create
from datasets.data import read_pairs, SyntheWorld
from datasets.sampling import class_aware_sampler
from experiments.runtime import read_config
from losses.segmentation import segmentation_loss


def test_sampler_and_weighted_loss(tmp_path):
    create(tmp_path)
    ds = SyntheWorld(read_pairs(tmp_path)['train'],64)
    assert list(class_aware_sampler(ds,42)) == list(class_aware_sampler(ds,42))
    x = torch.randn(2,4,64,64,requires_grad=True)
    y = torch.stack([ds[0][1],ds[1][1]])
    cfg = read_config(Path('configs/baseline.yaml'))['loss']
    cfg['class_weights'] = [1.,2.,3.,4.]
    loss = segmentation_loss(x,y,cfg)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("method", ["baseline", "csas", "c7", "c8"])
def test_epoch_resume_equivalence(tmp_path, method):
    create(tmp_path/'data')
    env = dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    config_path='configs/baseline.yaml'
    if method=='csas':
        path=tmp_path/'csas.yaml'
        path.write_text(yaml.safe_dump({'modules':{'csas':True},'class_scale':{'enabled':True,'cache':str(tmp_path/'cache')}}))
        config_path=str(path)
    if method=='c7':
        path=tmp_path/'c7.yaml'
        path.write_text(yaml.safe_dump({'context_scale':{'enabled':True,'probability':1.,'min_scale':.7,'max_scale':.9}}))
        config_path=str(path)
    if method=='c8':
        path=tmp_path/'c8.yaml'
        path.write_text(yaml.safe_dump({'scale_consistency':{'enabled':True,'probability':1.,
            'scale':.5,'weight':.1,'warmup_epochs':0,'ramp_epochs':1,'boundary_radius':1}}))
        config_path=str(path)
    command = [sys.executable,'-m','experiments.train','--config',config_path,
               '--data-root',str(tmp_path/'data'),'--size','64','--epochs','2',
               '--warmup-epochs','0','--batch-size','2','--workers','0','--device','cpu']
    def run(extra):
        result = subprocess.run(command+extra,env=env,capture_output=True,text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    run(['--output',str(tmp_path/'split'),'--stop-after-epoch','1'])
    assert not (tmp_path/'split/final_results.json').exists()
    run(['--output',str(tmp_path/'split'),'--resume'])
    run(['--output',str(tmp_path/'whole')])
    a = torch.load(tmp_path/'split/last_checkpoint.pth',weights_only=True)
    b = torch.load(tmp_path/'whole/last_checkpoint.pth',weights_only=True)
    assert a['epoch'] == b['epoch'] == 2
    for key in a['model']:
        torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    assert a['optimizer']['param_groups'] == b['optimizer']['param_groups']
    for param_id, state in a['optimizer']['state'].items():
        for key,value in state.items():
            torch.testing.assert_close(value,b['optimizer']['state'][param_id][key],rtol=0,atol=0)
    with (tmp_path/'split/metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [r['epoch'] for r in rows] == ['1','2']
    assert 'dice_water' in rows[0] and 'peak_cuda_mb' in rows[0]
    if method=='c8':
        assert all(int(r['auxiliary_batches']) == 2 for r in rows)
        assert all(int(r['optimizer_step_attempts']) == 2 for r in rows)
        assert (tmp_path/'split/training_diagnostics_epoch_2.json').exists()
