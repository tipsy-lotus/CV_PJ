import numpy as np
from metrics.regions import RegionMetrics

def test_false_positives_and_ignore():
    thresholds=[None,[.1,.3],[.1,.3],[.1,.3]]
    truth=np.zeros((10,10),dtype=np.uint8)
    truth[0:2,0:2]=1
    pred=truth.copy()
    pred[5:7,5:7]=1
    m=RegionMetrics(thresholds);m.update(pred,truth)
    r=m.compute()['buildings']['small']
    assert r['precision']==.5 and r['recall']==1
    assert abs(r['f1']-2/3)<1e-9
    truth[5:7,5:7]=255
    m=RegionMetrics(thresholds);m.update(pred,truth)
    assert m.compute()['buildings']['small']['f1']==1
    empty=RegionMetrics(thresholds);empty.update(np.zeros_like(truth),np.zeros_like(truth))
    assert empty.compute()['water']['small']['f1'] is None
