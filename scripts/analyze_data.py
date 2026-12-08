"""Cache training statistics without accessing validation labels."""
import argparse
import json
from pathlib import Path
from datasets.statistics import build_statistics

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('logs/train_statistics.json'))
    p.add_argument('--cache',type=Path,default=Path('logs/class_scale_cache'))
    args=p.parse_args()
    summary,records=build_statistics(args.data_root,args.cache)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for path,value in [(args.output,summary),(args.output.with_name(args.output.stem+'_per_image.json'),records)]:
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
        temp.replace(path)
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
