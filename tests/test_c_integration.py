import os
import subprocess
import sys
import json
from pathlib import Path
import pytest
import yaml
from scripts.make_mock_data import create

@pytest.mark.parametrize('flag',['weighted_ce','class_aware_sampling','scale_aware_sampling','csas'])
def test_c_training_entrypoint(tmp_path,flag):
    create(tmp_path/'data')
    config={'modules':{flag:True},'class_scale':{'enabled':True,'auto_weights':flag=='weighted_ce','cache':str(tmp_path/'cache')}}
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(config))
    command=[sys.executable,'-m','experiments.train','--config',str(path),'--data-root',str(tmp_path/'data'),
        '--size','64','--epochs','1','--warmup-epochs','0','--batch-size','2','--workers','0','--device','cpu','--output',str(tmp_path/'run')]
    result=subprocess.run(command,capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
    assert result.returncode==0,result.stdout+result.stderr
    final=json.loads((tmp_path/'run/final_results.json').read_text())
    assert 'small_region_f1' in final['validation']
    saved=yaml.safe_load((tmp_path/'run/config.yaml').read_text())
    assert saved['data']['statistics_fingerprint']
    assert (tmp_path/'run/sampling_diagnostics.json').exists()
    assert not saved['modules']['mixstyle'] and not saved['modules']['boundary_head']
