import sys,torch,math
from pathlib import Path
from experiments.ema import EMA
from experiments.runtime import load_model
if len(sys.argv)==1:
    m=torch.nn.Sequential(torch.nn.Linear(3,2),torch.nn.BatchNorm1d(2)).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.01)
    ema=EMA(m,opt,.999)
    sc=torch.amp.GradScaler("cuda",init_scale=128)
    for i in range(3):
        opt.zero_grad()
        x=m(torch.randn(6,3,device="cuda")).square().mean()
        sc.scale(x if i!=1 else x*torch.inf).backward()
        sc.step(opt)
        sc.update()
        if i==0: init=m[0].weight.detach().clone()
        assert ema.steps==[1,1,2][i]
    torch.testing.assert_close(ema.net[0].weight,init.lerp(m[0].weight,.001))
    assert ema.net[1].num_batches_tracked.item()==3
    print('EMA math and AMP skipped step PASS')
else:
    d=Path(sys.argv[1])
    c=torch.load(d/'last_checkpoint.pth',map_location='cpu',weights_only=True)
    h=c['history']
    assert c['epoch']==len(h)==2 and c['ema_steps']>h[0]['ema_steps']>0
    assert c['amp'] and c['optimizer']['state'] and c['scaler']
    assert any(not torch.equal(t,c['online_model'][k]) for k,t in c['model'].items())
    for r in h:
        assert all(math.isfinite(r[k]) for k in ['train_loss','val100_dice3','raw_val100_dice3','dice_water'])
    for k in ['best_val100','best_checkpoint']:
        model,_=load_model(d/(k+'.pth'),torch.device('cpu'))
    print(d,'PASS',c['ema_steps'],max(r['peak_cuda_mb'] for r in h))
