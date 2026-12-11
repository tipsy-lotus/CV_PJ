import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from datasets.context_scale import ContextScaleDataset, shrink_view
from datasets.data import SyntheWorld, read_pairs
from datasets.target_crop import build_training_dataset
from experiments.config import validate_config
from experiments.runtime import read_config, seed_everything, make_loader
from scripts.check_context_scale import geometry, region_survival
from scripts.make_mock_data import create


def config():
    return read_config(Path('configs/class_scale/C7_context_scale_local.yaml'))


def test_geometry_padding_discrete_labels_and_full_view():
    image = torch.arange(3*8*8).float().reshape(3,8,8)/192
    target = torch.tensor([[0,0,1,1,2,2,3,3]]*8)
    x,y,box = shrink_view(image,target,.5)
    assert box == (2,2,4,4)
    assert set(y.unique().tolist()) == {0,1,2,3,255}
    assert torch.equal(y[2:6,2:6],torch.tensor([[0,1,2,3]]*4))
    assert (y==255).sum()==48
    torch.testing.assert_close(x[:,0,0],image.mean((-2,-1)))
    assert image.shape==x.shape and target.shape==y.shape


def test_all_ignore_fallback_does_not_create_empty_training_image():
    x=torch.rand(3,8,8);y=torch.full((8,8),255)
    y[0,0]=1  # nearest-exact downsample misses this pixel
    a,b,box=shrink_view(x,y,.5)
    assert a is x and b is y and box==(0,0,8,8)


@pytest.mark.parametrize('mode',['absent','disabled','zero_probability'])
def test_disabled_is_exact_baseline_including_rng(tmp_path, mode):
    create(tmp_path);cfg=config();cfg['data']['size']=64
    if mode=='absent':cfg.pop('context_scale')
    elif mode=='disabled':cfg['context_scale']['enabled']=False
    else:cfg['context_scale']['probability']=0
    pairs=read_pairs(tmp_path)['train']
    baseline=SyntheWorld(pairs,64,crop_min_scale=.8)
    actual=build_training_dataset(pairs,cfg)
    assert type(actual) is SyntheWorld
    seed_everything(43);a=baseline[0];state=random.getstate();torch_state=torch.get_rng_state()
    seed_everything(43);b=actual[0]
    assert random.getstate()==state and torch.equal(torch.get_rng_state(),torch_state)
    assert all(torch.equal(x,y) for x,y in zip(a,b))


def test_active_policy_preserves_baseline_random_stream_and_reseeds(tmp_path):
    create(tmp_path);cfg=config();cfg['data']['size']=64;cfg['context_scale']['probability']=1
    pairs=read_pairs(tmp_path)['train'];base=SyntheWorld(pairs,64,crop_min_scale=.8)
    wrapped=build_training_dataset(pairs,cfg)
    seed_everything(43);base[0];py_state=random.getstate();np_state=np.random.get_state();th_state=torch.get_rng_state()
    seed_everything(43);a=wrapped[0]
    assert random.getstate()==py_state
    assert np.array_equal(np.random.get_state()[1],np_state[1])
    assert torch.equal(torch.get_rng_state(),th_state)
    assert len(wrapped)==len(base) and wrapped.pairs is pairs
    seed_everything(44);wrapped[0]
    seed_everything(43);b=wrapped[0]
    assert all(torch.equal(x,y) for x,y in zip(a,b))


def test_image_coverage_and_windows_spawn_workers_are_reproducible(tmp_path):
    create(tmp_path);cfg=config();cfg['data']['size']=64;cfg['training'].update(batch_size=2,workers=2)
    pairs=read_pairs(tmp_path)['train'];dataset=build_training_dataset(pairs,cfg)
    loader=make_loader(dataset,cfg,torch.device('cpu'),train_seed=43)
    indices=list(loader.sampler)
    assert sorted(indices)==list(range(len(dataset)))
    # Recreate loader because enumerating its shared RNG changes later order.
    first=list(make_loader(dataset,cfg,torch.device('cpu'),train_seed=43))
    second=list(make_loader(dataset,cfg,torch.device('cpu'),train_seed=43))
    assert len(first)==len(second)
    for a,b in zip(first,second):
        assert all(torch.equal(x,y) for x,y in zip(a,b))


@pytest.mark.parametrize('key,value',[('min_scale',0),('max_scale',1.1),('probability',float('nan')),('enabled',1)])
def test_invalid_parameters_are_rejected(key,value):
    cfg=config();cfg['context_scale'][key]=value
    with pytest.raises(ValueError):validate_config(cfg)


def test_competing_c_factors_cannot_be_silently_stacked():
    cfg=config();cfg['class_scale']={'enabled':True}
    with pytest.raises(ValueError,match='independently'):validate_config(cfg)
    cfg=config();cfg['modules']['class_aware_sampling']=True
    with pytest.raises(ValueError,match='independently'):validate_config(cfg)


def test_region_disappearance_is_geometry_not_model_metric(tmp_path):
    target=torch.zeros(8,8,dtype=torch.long);target[0,0]=1;target[2:6,2:6]=3
    thresholds=[None,[.1,.5],[.1,.5],[.5,.8]]
    result=region_survival(target,(2,2,4,4),thresholds,.001)
    assert result['1']['small']=={'support':1,'survived':0}
    assert result['3']['small']=={'support':1,'survived':1}
    create(tmp_path);cfg=config();cfg['data']['size']=64
    stats=geometry(cfg,read_pairs(tmp_path)['train'])
    assert stats['summary']['samples']>0
    assert all(r['output_shape']==[64,64] for r in stats['per_image'])


def test_metric_reference_does_not_change_baseline_training_or_source_file():
    from experiments.evaluate import region_reference
    cfg=read_config(Path('configs/baseline.yaml'));saved=copy.deepcopy(cfg)
    reference=Path('configs/class_scale/C7_context_scale_local.yaml');raw=reference.read_bytes()
    updated,record=region_reference(cfg,reference)
    assert cfg==saved and reference.read_bytes()==raw
    assert updated['model']==cfg['model'] and updated['modules']==cfg['modules']
    assert updated['data']==cfg['data'] and updated['training']==cfg['training'] and updated['loss']==cfg['loss']
    assert 'context_scale' not in updated and 'target_crop' not in updated
    assert updated['evaluation']['region_thresholds'][1]==[.002178192138671875,.0065765380859375]
    assert record['sha256']
