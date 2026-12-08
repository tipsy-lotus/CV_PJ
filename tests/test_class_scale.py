import numpy as np
import pytest
from datasets.class_scale import ce_weights,sampling_probabilities,sampling_diagnostics


def records():
    return [dict(pixels=[90,10,0,0],shape=[10,10],areas=[[90],[10],[],[]]),
            dict(pixels=[70,0,20,10],shape=[10,10],areas=[[70],[],[20],[1]*10]),
            dict(pixels=[0,0,0,0],shape=[10,10],areas=[[],[],[],[]])]


def test_ce_scale_and_sampling():
    counts=np.array([90,10,20,10])
    w=np.array(ce_weights(counts))
    assert counts/counts.sum()@w==pytest.approx(1)
    assert w.max()/w.min()<=3
    thresholds=[[.01,.1]]*4
    for mode in ['class','scale','csas']:
        p=sampling_probabilities(records(),thresholds,mode)
        assert p.sum()==pytest.approx(1)
        assert p[2]==0 and np.all(p[:2]>=.25)
        assert sampling_diagnostics(records(),thresholds,p)==sampling_diagnostics(records(),thresholds,p)
    pc=sampling_probabilities(records(),thresholds,'class')
    ps=sampling_probabilities(records(),thresholds,'scale')
    joint=sampling_probabilities(records(),thresholds,'csas')
    np.testing.assert_allclose(joint,.5*pc+.5*ps)
    assert ps[1]>ps[0]


def test_missing_regions_uniform_fallback():
    p=sampling_probabilities(records(),[None]*4,'scale')
    np.testing.assert_allclose(p,[.5,.5,0])
    with pytest.raises(ValueError):ce_weights([0,0,0,0])
