import os,torch
from pathlib import Path
from experiments import train_v2 as t
orig=t.read_pairs
t.read_pairs=lambda root:{k:v[:48 if k=='train' else 8] for k,v in orig(root).items()}
for name,end in [('AB_control',1),('ABC2',2)]:
    cfg=t.read_config(Path('configs',name+'.yaml'))
    print(name,cfg['training'],cfg.get('ema'))
    assert cfg['experiment']['seed']==42
    cfg['training']['workers']=0
    if end==2:
        cfg['scale_consistency'].update(warmup_epochs=0,probability=1.0)
    out=Path('..','smoke_retry_'+name)
    for e in range(1,end+1):
        t.run(cfg,Path(os.environ['DATA']),Path(os.environ['VAL']),out,torch.device('cuda'),resume=e>1,stop_after=e)
        c=torch.load(out/'last_checkpoint.pth',map_location='cpu',weights_only=True)
        assert c['amp'] and c['optimizer']['state'] and c['scaler'] and c['epoch']==e
        if end==2:
            h=c['history']
            assert h[-1]['auxiliary_batches']>0 and c['ema_steps']>(h[0]['ema_steps'] if e>1 else 0)
            assert any(not torch.equal(x,c['online_model'][k]) for k,x in c['model'].items())
        else:
            assert 'online_model' not in c
        print(name,e,'PASS',c.get('ema_steps'),torch.cuda.max_memory_reserved()/2**30)
        del c
