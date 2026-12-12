"""Train-only preparation and bounded resource checks, never saves model weights."""
import argparse,copy,hashlib,json
from pathlib import Path
import subprocess,sys

METHODS={'C1':'C1_weighted_ce','C2':'C2_class_sampling','C4':'C4_csas','C10':'C10_scale_supervision'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['prepare','engineering'],required=True)
    p.add_argument('--method',choices=list(METHODS));p.add_argument('--folder',type=Path,required=True);a=p.parse_args()
    from experiments.runtime import read_config,replace_json
    from datasets.data import read_pairs
    from datasets.target_crop import build_training_dataset
    root=Path('../data/syntheworld');pairs=read_pairs(root);a.folder.mkdir(parents=True,exist_ok=True)
    if a.mode=='prepare':
        from experiments.prepare_c import prepare_c
        for method,name in METHODS.items():
            config=read_config(Path('configs/class_scale/'+name+'_formal.yaml'))
            config['data'].update(root=str(root),train_count=len(pairs['train']),val_count=len(pairs['validation']),manifest_sha256=hashlib.sha256((root/'pairs.csv').read_bytes()).hexdigest())
            dataset=build_training_dataset(pairs['train'],config)
            if config.get('class_scale',{}).get('enabled'):prepare_c(dataset,config,root)
            report=dict(purpose='Train-only full-statistic/sampler preparation, not a formal experiment',method=method,
                        config=config,diagnostics=getattr(dataset,'sampling_diagnostics',None),
                        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
            dest=a.folder/(method+'_prepared.json')
            if dest.exists():raise FileExistsError(dest)
            replace_json(dest,report)
            print(json.dumps(dict(method=method,state='prepared',fingerprint=config['data'].get('statistics_fingerprint'),class_weights=config['loss']['class_weights'])),flush=True)
            del dataset,config,report
        return
    if a.method is None:p.error('--method required for engineering')
    record=json.loads((a.folder/(a.method+'_prepared.json')).read_text())
    temporary=copy.deepcopy(record['config'])
    # Full sampler is diagnosed above; two-batch GPU resource check uses fixed16 TRAIN images.
    overrides=dict(class_scale_enabled=False,class_aware_sampling=False,scale_aware_sampling=False,csas=False)
    temporary.get('class_scale',{})['enabled']=False
    for key in ('class_aware_sampling','scale_aware_sampling','csas'):temporary['modules'][key]=False
    epoch=0
    if a.method=='C10':temporary['scale_consistency']['probability']=1.;epoch=6
    from scripts.check_target_crop import engineering
    result=engineering(temporary,pairs['train'],epoch=epoch)
    if result['optimizer_steps']!=2:raise ValueError('Expected two finite AMP optimizer updates')
    if a.method=='C10' and result['training_diagnostics'].get('auxiliary_batches')!=2:raise ValueError('Auxiliary supervision not exercised')
    dest=a.folder/(a.method+'_engineering.json')
    if dest.exists():raise FileExistsError(dest)
    replace_json(dest,dict(purpose='Engineering only, two real TRAIN batches, temporary random model, no saved weights or accuracy claim',method=a.method,engineering_overrides=overrides,forced_aux_probability=1. if a.method=='C10' else None,result=result))
    print(json.dumps(dict(method=a.method,state='finite_two_updates',allocated_mib=result['peak_allocated_mib'],reserved_mib=result['peak_reserved_mib'])),flush=True)


if __name__=='__main__':main()
