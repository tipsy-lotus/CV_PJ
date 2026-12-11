"""Train-label geometry diagnosis and optional two-batch AMP engineering check."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image

from datasets.data import SyntheWorld, read_pairs, choose_pairs
from datasets.target_crop import TargetCropPolicy, build_training_dataset
from experiments.runtime import read_config, replace_json


def contains(box, target):
    return box[0] <= target[0] and box[1] <= target[1] and target[2] <= box[2] and target[3] <= box[3]


def geometry(config, pairs):
    """Only masks and image dimensions; full-region retention is measured before resize."""
    size = config['data']['size']
    old = SyntheWorld([], size, crop_min_scale=config['data']['crop_min_scale'])
    new = build_training_dataset([], config)
    records, prepare_seconds = [], 0.0
    elapsed = dict(C5=0.0, C6=0.0)
    for pair in pairs:
        raw = pair.mask.read_bytes()
        with Image.open(pair.mask) as source:
            mask = source.copy()
        with Image.open(pair.image) as source:
            if source.size != mask.size:
                raise ValueError('Misaligned real training image and label')
        t = perf_counter();targets, hit = new.policy.candidates(mask);prepare_seconds += perf_counter()-t
        seed = int.from_bytes(hashlib.blake2b(f"{config['experiment']['seed']}:{pair.id}".encode(), digest_size=8).digest(), 'little')
        original = np.asarray(mask)
        row = dict(id=pair.id, label_sha256=hashlib.sha256(raw).hexdigest(), shape=list(original.shape),
                   original_pixels=[int((original == c).sum()) for c in range(4)],
                   small_regions=[sum(b[4] == c for b in targets) for c in range(1, 4)],
                   cache_hit_at_preparation=hit, variants={})
        for name, dataset in [('C5', old), ('C6', new)]:
            random.seed(seed)
            if name == 'C5':
                # Probe only the original crop draws, then restore all RNG state.
                before = random.getstate()
                cropped = random.random() < .5
                box = TargetCropPolicy.uniform_box(mask.size, dataset.crop_min_scale) if cropped else (0, 0, mask.width, mask.height)
                random.setstate(before)
                info = dict(mode='uniform' if cropped else 'no_crop', box=list(box))
            blank = Image.new('RGB', mask.size)
            t = perf_counter();_, transformed = dataset.augment(blank, mask);elapsed[name] += perf_counter()-t
            if name == 'C6':
                info = dataset.last_crop
                box = info['box']
                if 'target' in info and not contains(box, info['target']):
                    raise ValueError('Selected small region was not fully retained')
            pixels = np.asarray(transformed.resize((size, size), Image.Resampling.NEAREST))
            if not np.isin(pixels, [0, 1, 2, 3, 255]).all():
                raise ValueError('Crop introduced invalid labels')
            row['variants'][name] = dict(info, full_regions=[sum(b[4] == c and contains(box, b) for b in targets) for c in range(1, 4)],
                pixels=[int((pixels == c).sum()) for c in range(4)], ignored=int((pixels == 255).sum()),
                crop_area_fraction=(box[2]-box[0])*(box[3]-box[1])/original.size)
        assert (row['variants']['C5']['mode'] == 'no_crop') == (row['variants']['C6']['mode'] == 'no_crop')
        records.append(row)
    support = np.asarray([r['small_regions'] for r in records], dtype=np.int64).sum(0)
    original_pixels = np.asarray([r['original_pixels'] for r in records], dtype=np.int64).sum(0)
    summary = dict(samples=len(records), unique_images=len({r['id'] for r in records}),
        original_pixels=original_pixels.tolist(), original_pixel_fractions=(original_pixels/original_pixels.sum()).tolist(),
        small_region_support=support.tolist(), class_order=['other','buildings','water','trees'],
        region_class_order=['buildings','water','trees'], preparation_seconds=prepare_seconds,
        preparation_cache_hits=sum(r['cache_hit_at_preparation'] for r in records), variants={})
    for name in ['C5','C6']:
        values = [r['variants'][name] for r in records]
        totals = np.asarray([v['pixels'] for v in values], dtype=np.int64).sum(0)
        full = np.asarray([v['full_regions'] for v in values], dtype=np.int64).sum(0)
        modes = Counter(v['mode'] for v in values)
        selected = Counter(str(v['target'][4]) for v in values if 'target' in v)
        summary['variants'][name] = dict(pixel_counts=totals.tolist(), pixel_fractions=(totals/totals.sum()).tolist(),
            fully_retained=full.tolist(), full_retention_fraction=[int(x)/int(y) if y else None for x,y in zip(full,support)],
            modes=dict(modes), guided_target_classes=dict(selected), selected_targets_checked=sum(selected.values()),
            mean_crop_area_fraction=float(np.mean([v['crop_area_fraction'] for v in values])),
            augmentation_seconds=elapsed[name], augmentation_cache_note='C6 uses candidates warmed by diagnostic preparation, not cold epoch timing')
    return dict(summary=summary, per_image=records)


def assert_gpu_idle():
    if os.name != 'posix':
        return
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if p.parent.stat().st_uid != os.getuid():continue
            args = p.read_bytes().decode().split('\0')
        except (OSError, UnicodeError):continue
        if any(args[i:i+2] in [['-m','experiments.train'],['-m','experiments.predict'],['-m','scripts.error_analysis']] for i in range(len(args)-1)):
            raise RuntimeError('Existing GPU work must finish before engineering check')


def engineering(config, pairs, *, epoch=0):
    import torch
    from experiments.runtime import make_loader, seed_everything, amp_enabled
    from experiments.train import train_epoch
    from models.unet import build_model
    assert_gpu_idle()
    if not torch.cuda.is_available():raise RuntimeError('GPU required for AMP engineering gate')
    device = torch.device('cuda');seed = config['experiment']['seed'];seed_everything(seed)
    batch = config['training']['batch_size']
    dataset = build_training_dataset(choose_pairs(pairs, 2*batch, seed), config)
    loader = make_loader(dataset, config, device, train_seed=seed+1)
    assert len(loader) == 2
    model = build_model(config).to(device)
    options = config['training']
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['learning_rate'], weight_decay=options['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled(config,device))
    checked = dict(optimizer_steps=0, finite_gradient_tensors=0)
    def check_step(opt, args, kwargs):
        for group in opt.param_groups:
            for parameter in group['params']:
                if parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all().item():raise ValueError('Nonfinite unscaled gradient before optimizer step')
                    checked['finite_gradient_tensors'] += 1
        checked['optimizer_steps'] += 1
    hook = optimizer.register_step_pre_hook(check_step)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start = perf_counter()
    diagnostics = {}
    loss = train_epoch(model, loader, optimizer, scaler, config, device, epoch=epoch,
                       diagnostics=diagnostics)
    torch.cuda.synchronize();seconds=perf_counter()-start;hook.remove()
    if not math.isfinite(loss) or checked['optimizer_steps'] < 1:raise ValueError('AMP engineering check did not perform a finite optimization step')
    return dict(purpose='two real training batches only; temporary model; no validation, saved weights or formal experiment',
        batch_size=batch, batches=len(loader), loss=loss, seconds=seconds, **checked,
        amp=scaler.is_enabled(), amp_scale_after=scaler.get_scale(), gpu=torch.cuda.get_device_name(),
        training_diagnostics=diagnostics,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--samples',type=int,default=512);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--engineering',action='store_true');args=p.parse_args()
    if args.output.exists():raise ValueError('Use a unique diagnostic output file')
    config=read_config(args.config)
    if not config.get('target_crop',{}).get('enabled'):raise ValueError('Enabled target crop required')
    train=read_pairs(args.data_root)['train']
    if not 1 <= args.samples <= len(train):raise ValueError('Invalid training subset size')
    manifest=hashlib.sha256((args.data_root/'pairs.csv').read_bytes()).hexdigest()
    config['data'].update(root=str(args.data_root),manifest_sha256=manifest)
    result=geometry(config,choose_pairs(train,args.samples,config['experiment']['seed']))
    result.update(purpose='fixed training subset geometry simulation; not realized epoch exposure or model accuracy',
        training_count=len(train),selected_fraction=args.samples/len(train),manifest_sha256=manifest,
        config=config,source_commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip(),
        policy_source_sha256=hashlib.sha256(Path('datasets/target_crop.py').read_bytes()).hexdigest(),
        diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        retention_definition='original small eight-connected semantic component fully inside pre-resize crop; Other excluded; not instances or IoU',
        labels_note='training masks only; cached binding is checked on access; image pixels replaced with blank RGB for geometry')
    if args.engineering:result['engineering']=engineering(config,train)
    args.output.parent.mkdir(parents=True,exist_ok=True);replace_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['per_image','config']},indent=2),flush=True)


if __name__=='__main__':main()
