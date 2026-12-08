"""Produce bounded sampler exposure diagnostics from train-only cached records."""
import argparse
import json
from pathlib import Path
from datasets.class_scale import ce_weights,meaningful_thresholds,sampling_probabilities,sampling_diagnostics

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--statistics',type=Path,default=Path('logs/c_train_statistics_v2.json'))
    p.add_argument('--output',type=Path,default=Path('docs/results/c_sampling_diagnostics.json'))
    args=p.parse_args()
    summary=json.loads(args.statistics.read_text())
    records=json.loads(args.statistics.with_name(args.statistics.stem+'_per_image.json').read_text())
    minimum=16/(512*512)
    thresholds=meaningful_thresholds(records,minimum)
    result=dict(statistics_fingerprint=summary['fingerprint'],minimum_area=minimum,thresholds=thresholds,
        ce_weights=ce_weights(summary['pixels']),uniform_mix=.5,cap=3,methods={})
    for mode in ['class','scale','csas']:
        probability=sampling_probabilities(records,thresholds,mode,min_area=minimum)
        result['methods'][mode]=sampling_diagnostics(records,thresholds,probability,min_area=minimum)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
