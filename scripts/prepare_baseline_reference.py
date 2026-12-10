"""Wrap a legacy E01 U-Net checkpoint without changing its learned weights."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import yaml
import segmentation_models_pytorch as smp
from experiments.runtime import load_model, save_checkpoint


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--region-reference', type=Path, default=Path('docs/results/c_formal/config.yaml'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    original_sha = sha256(args.checkpoint)
    original = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    config = copy.deepcopy(original['config'])
    if config['model'] != {'name': 'unet', 'encoder': 'resnet34'} or 'modules' in config:
        raise ValueError('Expected legacy ResNet34-U-Net without module flags')
    defaults = yaml.safe_load(Path('configs/defaults.yaml').read_text(encoding='utf-8'))
    config['modules'] = {name: False for name in defaults['modules']}
    reference = yaml.safe_load(args.region_reference.read_text(encoding='utf-8'))
    added_evaluation = {key: copy.deepcopy(reference['evaluation'][key])
                        for key in ['region_thresholds', 'region_min_area']}
    config['evaluation'].update(added_evaluation)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in [('original_config.yaml', original['config']), ('evaluation_config.yaml', config)]:
        (args.output / name).write_text(yaml.safe_dump(value, sort_keys=False), encoding='utf-8')
    destination = args.output / 'compatible_checkpoint.pth'
    save_checkpoint(destination, dict(model=original['model'], config=config, epoch=original['epoch']))
    saved = torch.load(destination, weights_only=True, map_location='cpu')
    assert saved['model'].keys() == original['model'].keys()
    assert all(torch.equal(saved['model'][key], value) for key, value in original['model'].items())
    direct = smp.Unet(encoder_name='resnet34', encoder_weights=None, classes=4).eval()
    direct.load_state_dict(original['model'], strict=True)
    adapted, _ = load_model(destination, torch.device('cpu'))
    sample = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        torch.testing.assert_close(direct(sample), adapted(sample), rtol=0, atol=0)
    assert sha256(args.checkpoint) == original_sha
    report = dict(source=str(args.checkpoint), source_sha256=original_sha, epoch=original['epoch'],
                  model=config['model'], source_config=original['config'],
                  added_modules=config['modules'], added_evaluation=added_evaluation,
                  model_state_tensors_equal=True, cpu_fp32_forward_exact_match=True,
                  original_file_unchanged=True,
                  note='Metadata compatibility and common region diagnostics only; no training or weight update')
    (args.output / 'preparation_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
