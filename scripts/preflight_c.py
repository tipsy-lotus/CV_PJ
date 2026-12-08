"""A few real-data GPU steps for engineering verification; not a training experiment."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import torch
from datasets.data import read_pairs,choose_pairs,SyntheWorld
from datasets.class_scale import ce_weights
from experiments.runtime import read_config,seed_everything
from models.unet import build_model
from losses.segmentation import segmentation_loss

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--output',type=Path,default=Path('logs/c_preflight.json'))
    args=parser.parse_args()
    seed_everything(42)
    config=read_config(Path('configs/class_scale/C1_weighted_ce.yaml'))
    summary=json.loads(Path('logs/c_train_statistics.json').read_text())
    config['loss']['class_weights']=ce_weights(summary['pixels'])
    pairs=choose_pairs(read_pairs(Path('../data/syntheworld'))['train'],args.batch_size*2,42)
    dataset=SyntheWorld(pairs,512,crop_min_scale=.8)
    loader=torch.utils.data.DataLoader(dataset,batch_size=args.batch_size,num_workers=0)
    model=build_model(config).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter();losses=[]
    for images,targets in loader:
        images,targets=images.cuda(),targets.cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            logits=model(images)
        loss=segmentation_loss(logits,targets,config['loss'])
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        scaler.step(optimizer);scaler.update()
        losses.append(loss.item())
    result=dict(purpose='real-data engineering check only',batch_size=args.batch_size,steps=len(losses),
        losses=losses,seconds=perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,gpu=torch.cuda.get_device_name(),amp=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
