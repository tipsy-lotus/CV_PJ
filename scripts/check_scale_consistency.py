"""Exercise C8's active branch with two TRAIN batches; no formal model is saved."""
import argparse
import copy
import hashlib
from pathlib import Path
import subprocess

from datasets.data import read_pairs
from experiments.runtime import read_config, replace_json
from experiments.scale_consistency import enabled
from scripts.check_target_crop import engineering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve previous engineering checks; use a unique output')
    config = read_config(args.config)
    if not enabled(config):
        raise ValueError('Enabled independent scale consistency is required')
    temporary = copy.deepcopy(config)
    temporary['scale_consistency']['probability'] = 1.
    options = temporary['scale_consistency']
    epoch = options['warmup_epochs'] + options['ramp_epochs']
    pairs = read_pairs(args.data_root)['train']
    result = engineering(temporary, pairs, epoch=epoch)
    stats = result['training_diagnostics']
    if result['optimizer_steps'] != 2 or stats['auxiliary_batches'] != 2:
        raise ValueError('Both real AMP batches must exercise the auxiliary branch and update')
    record = dict(purpose='engineering only; forced two active train-only batches; no formal run or saved weights',
                  formal_config=str(args.config), formal_options=config['scale_consistency'],
                  engineering_overrides=dict(probability=1., epoch=epoch),
                  config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  manifest_sha256=hashlib.sha256((args.data_root/'pairs.csv').read_bytes()).hexdigest(),
                  training_count=len(pairs), result=result,
                  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  git_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    replace_json(args.output, record)
    import json
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
