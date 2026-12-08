"""Training-only class pixels and 8-connected semantic region area statistics."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
from datasets.data import read_pairs

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('logs/train_statistics.json'))
    args=p.parse_args(); counts=np.zeros(4,dtype=np.int64); areas=[[] for _ in range(4)]; ignored=0
    pairs=read_pairs(args.data_root)['train']
    for pair in pairs:
        with Image.open(pair.mask) as im: a=np.array(im)
        if not np.isin(a,[0,1,2,3,255]).all(): raise ValueError(str(pair.mask))
        ignored+=int((a==255).sum())
        for c in range(4):
            binary=a==c; counts[c]+=binary.sum()
            connected,n=label(binary,structure=np.ones((3,3)))
            areas[c].extend(np.bincount(connected.ravel(),minlength=n+1)[1:].tolist())
    result={'split':'train','samples':len(pairs),'pixels':counts.tolist(),'ignored':ignored,
            'fractions':(counts/max(counts.sum(),1)).tolist(),
            'semantic_regions':[{'count':len(a),'area_quantiles':np.quantile(a,[0,.25,.5,.75,1]).tolist() if a else []} for a in areas],
            'note':'Semantic connected regions are not object instances.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__': main()
