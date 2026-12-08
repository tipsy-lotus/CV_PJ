"""Resolve training-only statistics once per run, before configuration is saved."""
from pathlib import Path
from time import perf_counter
import numpy as np
from datasets.statistics import build_statistics
from datasets.class_scale import ce_weights,sampling_probabilities,sampling_diagnostics,meaningful_thresholds


def prepare_c(dataset,config,root):
    start=perf_counter()
    options=config['class_scale']
    summary,records=build_statistics(root,Path(options.get('cache','logs/class_scale_cache')))
    expected=options.get('expected_fingerprint')
    if expected and summary['fingerprint']!=expected:
        raise ValueError('Training statistics changed; prepare a new experiment configuration')
    config['data']['statistics_fingerprint']=summary['fingerprint']
    minimum=options.get('min_region_area',16/(512*512))
    thresholds=meaningful_thresholds(records,minimum)
    config['evaluation']['region_min_area']=minimum
    config['evaluation']['region_thresholds']=thresholds
    if config['modules']['weighted_ce'] and options.get('auto_weights'):
        config['loss']['class_weights']=ce_weights(summary['pixels'],options.get('cap',3))
    by_id={r['id']:r for r in records}
    active=[by_id[p.id] for p in dataset.pairs]
    flags=config['modules']
    mode='csas' if flags['csas'] else 'scale' if flags['scale_aware_sampling'] else 'class' if flags['class_aware_sampling'] else None
    diagnostic={'statistics':summary,'mode':mode}
    if mode:
        probability=sampling_probabilities(active,thresholds,mode,options.get('uniform_mix',.5),options.get('cap',3),minimum)
        dataset.sampling_probability=probability
        dataset.sampling_pixels=np.asarray([r['pixels'] for r in active],dtype=np.int64)
        dataset.sampling_region_counts=np.zeros((len(active),3,4),dtype=np.int64)
        for i,r in enumerate(active):
            for c in range(1,4):
                if thresholds[c] is None:continue
                a=np.asarray(r['areas'][c],dtype=float)/np.prod(r['shape'])
                lo,hi=thresholds[c]
                dataset.sampling_region_counts[i,c-1]=[(a<minimum).sum(),((a>=minimum)&(a<=lo)).sum(),((a>lo)&(a<=hi)).sum(),(a>hi).sum()]
        diagnostic['sampling']=sampling_diagnostics(active,thresholds,probability,config['experiment']['seed'],minimum)
    diagnostic['preparation_seconds']=perf_counter()-start
    dataset.sampling_diagnostics=diagnostic


def epoch_exposure(dataset,loader,seed):
    import torch
    draws=torch.multinomial(torch.as_tensor(dataset.sampling_probability,dtype=torch.double),
        len(dataset),replacement=True,generator=torch.Generator().manual_seed(seed)).numpy()
    if loader.drop_last:draws=draws[:len(loader)*loader.batch_size]
    counts=np.bincount(draws,minlength=len(dataset))
    pixels=dataset.sampling_pixels[draws].sum(0)
    return dict(seed=seed,kind='realized sampler sequence before geometric augmentation',draws=len(draws),
        unique_fraction=float((counts>0).mean()),max_repeats=int(counts.max()),
        pixel_fraction=(pixels/pixels.sum()).tolist(),
        region_counts=dataset.sampling_region_counts[draws].sum(0).tolist(),
        region_bins=['micro','small','medium','large'],per_image_draw_count=counts.tolist())
