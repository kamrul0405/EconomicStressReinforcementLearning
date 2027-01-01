"""Held-catchment cash ledger. All policy selection uses the other seven folds."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from feed_panel import *
from scarcity_env import actions
from activation_eval import ledger,check
from itertools import product
import argparse
def write(f,name,verify):
    p=D/(name+'.csv')
    if verify:
        pd.testing.assert_frame_equal(f.reset_index(drop=True),pd.read_csv(p),check_dtype=False,rtol=1e-7,atol=1e-7)
    else:f.to_csv(p,index=False,float_format='%.12g')
def nn(e,weights,cap,arm,input_id):
    x=e['x'][input_id]
    s=np.concatenate((x,np.full((*x.shape[:2],1),2*(cap-1))),axis=2).reshape(-1,6)
    ix=slice(arm*len(SEEDS),(arm+1)*len(SEEDS))
    w,b,A,c=[weights[k][ix] for k in ('W','b','A','c')]
    return (np.tanh(s@w+b)@A+c).argmax(2).reshape(len(SEEDS),-1,6)
def rule(e,inp,threshold):
    b,r,months=threshold;u=e['use'][inp]
    return np.where((u>=b)&(np.arange(6)<months),2,np.where(u>=r,1,0))
def tune(e,inp,lead):
    # Only months during which a purchase can beat rentals; include never-buy.
    grid=list(product(np.arange(12)/10,np.arange(12)/10,[1,2,3]))
    paid=[]
    for choice in grid:
        raw=rule(e,inp,choice)
        paid.append([ledger(e,raw,lead,0,cap)[0].sum() for cap in CAP])
    return [grid[k] for k in np.argmin(paid,axis=0)]
def components(e,raw,lead,cap):
    a=actions(raw)
    w=e['w'][:,None]; t=np.arange(6)
    live=t>=np.where(a==2,t,7).min(1)[:,None]+lead
    req=w*np.maximum(0,e['d']-(live|(a==1)))
    pool=np.zeros((len(e['tot']),6)); np.add.at(pool,e['id'],req)
    rent,buy=[np.bincount(e['id'],weights=(w*(a==k)).sum(1)) for k in [1,2]]
    burst=np.maximum(0,pool-cap*e['tot'][:,None]).sum(1)
    spot=pool.sum(1)
    paid=rent*.6+buy*2.4+spot+burst
    return np.stack((paid,rent,buy,spot,burst),1)
def evaluate(fold,name,lead):
    a=panel(name,fold,True);e=panel(name,fold,False)
    assert not set(a['meta'].provider)&set(e['meta'].provider)
    assert not set(a['meta'].parent)&set(e['meta'].parent)
    info=e['meta'].drop_duplicates(['origin','parent'])
    assert len(info)==len(e['tot'])
    cfg=[];frames=[]
    rules=[tune(a,i,lead) for i in range(3)]
    models={m:dict(np.load(D/f'{m}_{lead}_{fold}'/'ppo_3600.npz')) for m in ['MRI','CT']}
    other='CT' if name=='MRI' else 'MRI'
    # A transfer fitted in the other service must also omit all these providers.
    assert not set(panel(other,fold,True)['meta'].provider)&set(e['meta'].provider)
    for j,cap in enumerate(CAP):
        raw={arm:nn(e,models[name],cap,i,i) for i,arm in enumerate(ARMS)}
        raw['unadapted']=nn(e,models[name],cap,0,1)
        raw['transfer']=nn(e,models[other],cap,0,0)
        for i,arm in enumerate(ARMS):
            cfg.append([name,lead,fold,cap,arm,*rules[i][j]])
            raw['rule_'+arm]=rule(e,i,rules[i][j])[None]
        raw['buy']=np.full((1,*e['d'].shape),2)
        raw['rent']=np.full((1,*e['d'].shape),1)
        raw['spot']=np.zeros((1,*e['d'].shape))
        rows=[]
        for tag,arr in raw.items():
            for k,act in enumerate(arr):
                vals=components(e,act,lead,cap)
                np.testing.assert_allclose(ledger(e,act,lead,0,cap)[0],vals[:,0],atol=1e-7)
                check(e,act,lead,0,cap,vals[:,0])
                for idx,(period,region) in enumerate(zip(info.origin,info.parent)):
                    rows.append([name,lead,fold,cap,period,region,tag,SEEDS[k] if len(arr)>1 else 0,e['tot'][idx],*vals[idx]])
        frames.extend(rows)
    return frames,cfg
def main(verify):
    rows=[];cfg=[]
    for i,m,l in product(range(8),['MRI','CT'],[1,0]):
        v,w=evaluate(i,m,l);rows+=v;cfg+=w
        print(i,m,l,len(v),flush=True)
    cols='service lead fold cap period region policy seed units paid rental commitments spot overflow'.split()
    write(pd.DataFrame(rows,columns=cols),'ledgers',verify)
    write(pd.DataFrame(cfg,columns='service lead fold cap observation buy rent months'.split()),'thresholds',verify)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)