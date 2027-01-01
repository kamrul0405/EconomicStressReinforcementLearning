"""Joint rollouts, factorised PPO with per-site marginal cost rewards on CUDA."""
import time,json
import numpy as np
import pandas as pd
import torch as t
from feed_panel import *
from pathlib import Path

def train(name,fold,lead,latency=False):
    arms=['fresh','one','two'] if latency else ARMS
    dest=(D/'latency' if latency else D)/f'{name}_{lead}_{fold}'
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'run.json').exists():return
    assert t.cuda.is_available()
    start=time.monotonic()
    device='cuda'
    t.manual_seed(4119)
    t.backends.cuda.matmul.allow_tf32=False
    env=panel(name,fold,True,latency=latency)
    n=len(env['w']); g=len(env['tot'])
    S=len(SEEDS); L=S*3
    cv=lambda x:t.as_tensor(x,device=device,dtype=t.float32)
    w=cv(env['w'])[None,:,None];groups=t.as_tensor(env['id'],device=device,dtype=t.long)
    x=cv(env['x']).repeat_interleave(len(SEEDS),dim=0)
    d=cv(env['d'])[None]
    tot=cv(env['tot'])[None,:,None]
    # Each policy has its own actor and critic. Initial parameters paired by seed.
    rng=[np.random.default_rng(s) for s in SEEDS]
    def weight(i,j,std):
        v=np.stack([r.normal(size=(i,j)) for r in rng])
        return t.nn.Parameter(cv(v*std).repeat(3,1,1))
    def bias(j):return t.nn.Parameter(t.zeros((L,1,j),device=device))
    W=weight(6,32,.39);b=bias(32);A=weight(32,3,.02);c=bias(3)
    V=weight(6,32,.39);h=bias(32);J=weight(32,1,.15);k=bias(1)
    params=[W,b,A,c,V,h,J,k]
    opt=t.optim.Adam(params,lr=.006,eps=1e-5,fused=True)
    def actor(state):
        logits=t.bmm(t.tanh(t.bmm(state,W)+b),A)+c
        return logits.log_softmax(-1)
    def critic(state):
        return (t.bmm(t.tanh(t.bmm(state,V)+h),J)+k).squeeze(-1)
    history=[];active=t.zeros(L,device=device,dtype=t.long)
    print(t.cuda.get_device_name(),n,g,flush=True)
    for update in range(1,3600+1):
        rate=.00035+.00565*(1-update/3600)
        opt.param_groups[0]['lr']=rate
        with t.no_grad():
            # Synchronise exogenous cases and uniform action draws across matched arms.
            cap=.5*t.randint(1,4,(S,g,1),device=device).float().repeat(3,1,1)
            z=2*(cap.index_select(1,groups)-1)
            lag=lead
            inputs=z
            state=t.cat([x,inputs[:,:,None,:].expand(-1,-1,6,-1)],dim=-1).reshape(L,n*6,6)
            old=actor(state)
            uniform=t.rand(S,n*6,1,device=device).repeat(3,1,1)
            raw=(old.exp().cumsum(-1)[...,:2]<uniform).sum(-1)
            take=raw.view(L,n,6)
            buy=(take==2).int()
            alive=(buy.cumsum(2,dtype=t.int32)-buy==0)
            months=t.arange(6,device=device).view(1,1,6)
            signed=t.where((take==2)&alive,months,7).amin(2,keepdim=True)
            served=(months>=signed+lag)|((take==1)&alive)
            covered=d.clamp(max=1)*served
            charge=2.4
            fee=alive*(.6*(take==1)+charge*buy)
            request=w*(d-covered)
            pool=t.zeros((L,g,6),device=device).index_add_(1,groups,request)
            excess=pool-cap*tot
            local=excess.index_select(1,groups)
            # Counterfactual holds other policies fixed and removes this site's capacity.
            relief=(local+w*covered).relu()-local.relu()
            reward=(w*(covered-fee)+relief)/w.mean()
            ret=reward.flip(2).cumsum(2).flip(2).reshape(L,-1)
            mask=alive.view(L,-1).float()
            active+=alive.sum((1,2))
            count=mask.sum(1,keepdim=True)
            avg=lambda u:((u*mask).sum(1,keepdim=True)/count)
            advantage=ret-critic(state)
            centered=advantage-avg(advantage)
            adv=centered/(avg(centered.square())+.000001).sqrt()
            pick=lambda l:l.gather(2,raw[...,None]).squeeze(2)
            log0=pick(old)
        beta=.007+.293*max(0,min(1,(.9-update/3600)/.5))
        for _ in range(3):
            log=actor(state); ratio=(pick(log)-log0).exp()
            entropy=-(log.exp()*log).sum(-1)
            obj=t.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))
            loss=avg(-obj-beta*entropy+.25*(critic(state)-ret).square()).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if update%50==0 or update==1:
            with t.no_grad():
                total=((fee*w+request).sum((1,2))+excess.relu().sum((1,2)))/w.sum()
                vals=t.stack([total,avg(entropy).squeeze(-1),avg((ratio-1).abs()).squeeze(-1)],1).cpu().numpy()
                assert np.isfinite(vals).all()
                for j,v in enumerate(vals): history.append([update,arms[j//S],SEEDS[j%S],*v])
                print(update,round(time.monotonic()-start,2),vals[:,0].reshape(3,S).mean(1),flush=True)
        if update==3600:
            arrays={tag:v.detach().cpu().numpy() for tag,v in zip(['W','b','A','c','V','h','J','k'],params)}
            np.savez_compressed(dest/f'ppo_{update}.npz',**arrays)
    pd.DataFrame(history,columns=['update','policy','seed','training_cost','entropy','abs_ratio_change']).to_csv(dest/'training.csv',index=False)
    record=dict(modality=name,fold=fold,lead=lead,torch=t.__version__,device=t.cuda.get_device_name(),seeds=SEEDS,arms=arms,windows=n,group_windows=g,updates=3600,
        active_decisions=active.tolist(),replayed_site_months=L*n*6*3600,seconds=time.monotonic()-start,
        peak_MB=t.cuda.max_memory_allocated()/1e6)
    (dest/'run.json').write_text(json.dumps(record,indent=2))
    print('Completed',name,lead,fold,record['seconds'],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,choices=range(8))
    p.add_argument('--latency',action='store_true')
    args=p.parse_args()
    for i in ([args.fold] if args.fold is not None else range(8)):
        for lead in ([1] if args.latency else [1,0]):
            for name in ['MRI','CT']:
                train(name,i,lead,args.latency)