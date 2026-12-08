import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image

def create(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);rows=[]
    for split in ('train','validation'):
        for i in range(4):
            rng=np.random.default_rng(i+(100 if split=='validation' else 0))
            mask=np.tile(np.arange(64,dtype=np.uint8)//16,(64,1));mask[:2]=255
            image=rng.integers(0,256,(64,64,3),dtype=np.uint8)
            stem=f'{split}_{i}'
            Image.fromarray(image).save(root/f'{stem}.png');Image.fromarray(mask).save(root/f'{stem}_mask.png')
            rows.append(dict(id=stem,split=split,image=f'{stem}.png',mask=f'{stem}_mask.png'))
    with (root/'pairs.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['id','split','image','mask']);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.smoke/data');create(p.parse_args().root)
