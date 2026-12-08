import numpy as np
from PIL import Image
from datasets.statistics import build_statistics
from scripts.make_mock_data import create


def test_train_cache_and_content_invalidation(tmp_path):
    root=tmp_path/'data'
    create(root)
    # Reading validation labels would fail: statistics must not access them.
    for p in root.glob('validation_*_mask.png'): p.unlink()
    a,records=build_statistics(root,tmp_path/'cache')
    assert a['pixels']==[3968]*4
    assert a['ignored']==512
    assert a['image_presence']==[4]*4
    assert a['old_sampler']['effective_sample_size']==4
    b,_=build_statistics(root,tmp_path/'cache')
    assert a==b
    p=root/'train_0_mask.png'
    with Image.open(p) as im: mask=np.array(im)
    mask[2,0]=1
    Image.fromarray(mask).save(p)
    c,_=build_statistics(root,tmp_path/'cache')
    assert c['fingerprint']!=a['fingerprint']
    assert c['pixels'][0]==a['pixels'][0]-1
    assert c['pixels'][1]==a['pixels'][1]+1
