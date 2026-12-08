"""Bounded image-level class/scale sampling. Does not alter image geometry."""
import numpy as np


def ce_weights(pixel_counts, cap=3.0):
    counts=np.asarray(pixel_counts,dtype=float)
    if counts.shape!=(4,) or np.any(counts<0) or counts.sum()<=0 or cap<1:
        raise ValueError("Invalid class counts or cap")
    p=counts/counts.sum()
    # Clip relative to the most frequent class, then preserve E_pixel[weight]=1.
    raw=np.minimum(np.sqrt(p.max()/np.maximum(p,1e-12)),cap)
    return (raw/(p@raw)).tolist()


def sampling_probabilities(records, thresholds, mode, uniform_mix=.5, cap=3.0, min_area=0.0):
    if mode not in {"class","scale","csas"} or not 0<=uniform_mix<=1 or cap<1:
        raise ValueError("Invalid sampling options")
    pixels=np.asarray([r['pixels'] for r in records],dtype=float)
    valid=pixels.sum(1)>0
    if not valid.any(): raise ValueError("No labeled samples")
    totals=pixels.sum(0)
    fractions=pixels[:,1:]/np.maximum(pixels.sum(1,keepdims=True),1)
    global_fraction=totals[1:]/max(totals.sum(),1)
    class_score=(fractions/np.maximum(global_fraction,1e-12)).mean(1)
    small=np.zeros((len(records),3))
    for i,r in enumerate(records):
        for c in range(1,4):
            if thresholds[c] is not None:
                areas=np.asarray(r['areas'][c],dtype=float)/np.prod(r['shape'])
                small[i,c-1]=np.count_nonzero((areas>=min_area)&(areas<=thresholds[c][0]))
    # Log count limits the influence of highly fragmented semantic labels.
    per_class=np.log1p(small)
    means=per_class.mean(0)
    scale_score=(per_class/np.maximum(means,1e-12)).mean(1)
    def normalize(score):
        score=np.where(valid,score,0)
        if score.sum()==0: return valid/valid.sum()
        score=np.minimum(score/(score.sum()/valid.sum()),cap)
        return score/score.sum()
    pc,ps=normalize(class_score),normalize(scale_score)
    informed={"class":pc,"scale":ps,"csas":.5*pc+.5*ps}[mode]
    probability=uniform_mix*(valid/valid.sum())+(1-uniform_mix)*informed
    return probability


def sampling_diagnostics(records, thresholds, probability, seed=42, min_area=0.0):
    n=len(records)
    chosen=np.random.default_rng(seed).choice(n,n,p=probability)
    multiplicity=np.bincount(chosen,minlength=n)
    pixels=np.asarray([r['pixels'] for r in records],dtype=float)
    region_counts=np.zeros((n,3,4),dtype=np.int64)
    for i,r in enumerate(records):
        for c in range(1,4):
            if thresholds[c] is None: continue
            areas=np.asarray(r['areas'][c],dtype=float)/np.prod(r['shape'])
            low,high=thresholds[c]
            region_counts[i,c-1]=[(areas<min_area).sum(),((areas>=min_area)&(areas<=low)).sum(),((areas>low)&(areas<=high)).sum(),(areas>high).sum()]
    selected=pixels[chosen].sum(0)
    return dict(seed=seed,kind="numpy sampling simulation, not realized epoch order",scale_bins=["micro","small","medium","large"],samples=n,unique_fraction=float((multiplicity>0).mean()),
        max_repeats=int(multiplicity.max()),effective_sample_size=float(1/np.square(probability).sum()),
        probability_range=[float(probability.min()),float(probability.max())],
        original_pixel_fraction=(pixels.sum(0)/pixels.sum()).tolist(),
        sampled_pixel_fraction=(selected/selected.sum()).tolist(),
        original_region_counts=region_counts.sum(0).tolist(),
        sampled_region_counts=region_counts[chosen].sum(0).tolist())


def meaningful_thresholds(records, min_area):
    thresholds=[None]*4
    for c in range(1,4):
        values=[]
        for r in records:
            areas=np.asarray(r['areas'][c],dtype=float)/np.prod(r['shape'])
            values.extend(areas[areas>=min_area])
        thresholds[c]=np.quantile(values,[.25,.75]).tolist() if len(values) else None
    return thresholds
