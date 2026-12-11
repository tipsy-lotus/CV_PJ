from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from experiments.runtime import read_config
from scripts.check_target_crop import geometry, contains


def test_geometry_reports_complete_region_retention_without_instance_or_pixel_iou(tmp_path):
    config=read_config(Path('configs/class_scale/C6_target_retention_formal.yaml'))
    config['data']['manifest_sha256']='0'*64
    config['target_crop']['cache']=str(tmp_path/'cache')
    config['evaluation'].update(region_min_area=1/256,region_thresholds=[None,[.125,.5],[.125,.5],[.125,.5]])
    a=np.zeros((16,16),dtype=np.uint8);a[:3,:3]=1;a[8:10,8:10]=2;a[12:14,12:14]=3;a[5,5]=255
    mask=tmp_path/'mask.png';image=tmp_path/'image.png';Image.fromarray(a).save(mask);Image.new('RGB',(16,16)).save(image)
    pairs=[SimpleNamespace(id=f'train/{i}',mask=mask,image=image) for i in range(24)]
    result=geometry(config,pairs);s=result['summary'];assert s['unique_images']==24 and s['small_region_support']==[24]*3
    assert sum(s['variants']['C6']['modes'].values())==24
    assert s['variants']['C6']['selected_targets_checked']>0
    assert s['variants']['C5']['modes']['no_crop']==s['variants']['C6']['modes']['no_crop']
    for row in result['per_image']:
        v=row['variants']['C6']
        if 'target' in v:assert contains(v['box'],v['target'])
    again=geometry(config,pairs)
    assert result['per_image'][1]['variants']==again['per_image'][1]['variants']
    assert again['summary']['preparation_cache_hits']==24
