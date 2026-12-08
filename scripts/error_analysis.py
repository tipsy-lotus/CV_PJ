"""Fixed validation subset diagnostics and labeled prediction panels."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from datasets.data import read_pairs,choose_pairs,SyntheWorld
from experiments.runtime import load_model,device_for,amp_enabled
from metrics.segmentation import SegmentationMetrics
from metrics.regions import RegionMetrics

PALETTE=np.array([[128,128,128],[220,65,65],[55,125,230],[55,170,70]],dtype=np.uint8)

def color(mask):
    result=PALETTE[np.minimum(mask,3)].copy()
    result[mask==255]=0
    return Image.fromarray(result)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=Path('../data/syntheworld'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=128)
    p.add_argument('--device',default='auto')
    args=p.parse_args();device=device_for(args.device)
    model,config=load_model(args.checkpoint,device)
    pairs=choose_pairs(read_pairs(args.data_root)['validation'],args.limit,42)
    dataset=SyntheWorld(pairs,config['data']['size'])
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];worst={}
    for i,pair in enumerate(pairs):
        image,target=dataset[i]
        with torch.autocast(device.type,enabled=amp_enabled(config,device)):
            pred=model(image[None].to(device)).argmax(1).cpu()
        metric=SegmentationMetrics('cpu');metric.update(pred,target[None]);scores=metric.compute()
        region=RegionMetrics(config['evaluation']['region_thresholds'],min_area=config['evaluation']['region_min_area'])
        region.update(pred[0].numpy(),target.numpy());regions=region.compute()
        row=dict(id=pair.id,**scores,regions=regions);rows.append(row)
        candidates={name:value for name,value in scores['class_dice'].items() if value is not None and (target==['other','buildings','water','trees'].index(name)).any()}
        candidates.update({name+'_small':r['small']['f1'] for name,r in regions.items() if r['small']['f1'] is not None})
        for name,value in candidates.items():
            if name not in worst or value<worst[name][0]:
                worst[name]=(value,pair.id,image.clone(),target.clone(),pred[0].clone())
    for name,(score,id,image,target,pred) in worst.items():
        rgb=Image.fromarray((image.permute(1,2,0).numpy()*255).astype(np.uint8))
        error=np.zeros((*target.shape,3),dtype=np.uint8)
        error[((target!=pred)&(target!=255)).numpy()]=[255,80,80]
        panels=[rgb,color(target.numpy()),color(pred.numpy()),Image.fromarray(error)]
        size=rgb.width;canvas=Image.new('RGB',(size*4,size+60),'white');draw=ImageDraw.Draw(canvas)
        for j,(panel,title) in enumerate(zip(panels,['RGB','Ground truth','Prediction','Error (ignore masked)'])):
            canvas.paste(panel,(j*size,30));draw.text((j*size+5,5),title,fill='black')
        draw.text((5,size+35),f'{id} | {name}={score:.5f} | Other gray; Buildings red; Water blue; Trees green; Ignore black',fill='black')
        canvas.save(args.output/(name+'.png'))
    result=dict(checkpoint=str(args.checkpoint),subset='fixed seed42 validation subset; not full validation',samples=len(rows),
        examples={name:dict(id=v[1],score=v[0]) for name,v in worst.items()},per_image=rows)
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Analyzed {len(rows)} validation images; saved {len(worst)} panels')
if __name__=='__main__':main()
