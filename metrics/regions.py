"""Semantic component detection F1, not instance segmentation or pixel IoU."""
import numpy as np
from scipy.ndimage import label

class RegionMetrics:
    def __init__(self, thresholds, match_iou=.5, min_area=0.0):
        self.thresholds=thresholds
        self.min_area=min_area
        self.match_iou=match_iou
        self.counts=np.zeros((3,4,4),dtype=np.int64)

    def update(self,prediction,target):
        prediction=np.asarray(prediction)
        target=np.asarray(target)
        if prediction.shape!=target.shape or target.ndim!=2: raise ValueError('Expected aligned HW maps')
        valid=target!=255
        for c in range(1,4):
            if self.thresholds[c] is None: continue
            pred,npred=label((prediction==c)&valid,np.ones((3,3)))
            truth,ntrue=label((target==c)&valid,np.ones((3,3)))
            pa=np.bincount(pred.ravel(),minlength=npred+1)
            ta=np.bincount(truth.ravel(),minlength=ntrue+1)
            pb=np.searchsorted([np.nextafter(self.min_area,-np.inf),*self.thresholds[c]],pa[1:]/target.size,side='left')
            tb=np.searchsorted([np.nextafter(self.min_area,-np.inf),*self.thresholds[c]],ta[1:]/target.size,side='left')
            for b in pb:self.counts[c-1,b,0]+=1
            for b in tb:self.counts[c-1,b,1]+=1
            overlap=(pred>0)&(truth>0)
            # Sparse pairs avoid a quadratic component-by-component matrix.
            ids,intersection=np.unique(pred[overlap].astype(np.int64)*(ntrue+1)+truth[overlap],return_counts=True)
            candidates=[]
            for key,area in zip(ids,intersection):
                pi,ti=divmod(int(key),ntrue+1)
                iou=area/(pa[pi]+ta[ti]-area)
                if iou>=self.match_iou:candidates.append((float(iou),pi,ti))
            used_p,used_t=set(),set()
            for iou,pi,ti in sorted(candidates,reverse=True):
                if pi in used_p or ti in used_t:continue
                used_p.add(pi);used_t.add(ti)
                self.counts[c-1,pb[pi-1],2]+=1
                self.counts[c-1,tb[ti-1],3]+=1

    def compute(self):
        result={}
        for c,name in enumerate(['buildings','water','trees']):
            result[name]={}
            for b,size in enumerate(['micro','small','medium','large']):
                pred,true,mp,mt=map(int,self.counts[c,b])
                precision=mp/pred if pred else None
                recall=mt/true if true else None
                f1=None if pred+true==0 else (2*(precision or 0)*(recall or 0)/max((precision or 0)+(recall or 0),1e-12))
                result[name][size]=dict(predicted=pred,truth=true,matched_pred=mp,matched_truth=mt,precision=precision,recall=recall,f1=f1)
        return result
