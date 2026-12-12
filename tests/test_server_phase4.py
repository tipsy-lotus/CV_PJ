import copy
import pytest
from scripts.run_server_round import validate_round


def phase():
    return dict(paused=False,max_rounds=4,max_parallel=2,rounds=[dict(method=m,run=m+'_unique',state='planned',epochs=40,submission_limit=1,source_commit='a'*40,input_config_sha256='b'*64) for m in ('C1','C2','C4','C10')])


def test_exact_four_and_two_parallel_plan():
    assert validate_round(phase(),'C1_unique','a'*40,'b'*64)['method']=='C1'


@pytest.mark.parametrize('field,value',[('paused',True),('max_rounds',5),('max_parallel',3)])
def test_phase_limits(field,value):
    p=phase();p[field]=value
    with pytest.raises(ValueError):validate_round(p,'C1_unique','a'*40,'b'*64)


@pytest.mark.parametrize('field,value',[('state','running'),('epochs',41),('submission_limit',2),('source_commit','wrong'),('input_config_sha256','wrong')])
def test_no_restart_or_mutated_identity(field,value):
    p=phase();p['rounds'][0][field]=value
    with pytest.raises(ValueError):validate_round(p,'C1_unique','a'*40,'b'*64)
