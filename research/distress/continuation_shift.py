"""Train matched PPO continuations on screen calibration, then compare menu interactions.
See continuation_shift_protocol.md (written before training)."""
import argparse, time, json
from itertools import product
import numpy as np
import pandas as pd
from audit_information import D, H, ok, nextk, P, g, setup
from audit_ppo import mapping
from advance_report import map_first
from access_floor import C, N, propagate, EQUAL
from robustness25 import OLD, load_arm
from staff_value import CAL, TEST, QUOTES, models, values, select, measure

OUT=D/'continuation_shift'
ARMS=[('neither',False,None),('occupancy',True,None),('staff80',False,.8),('both80',True,.8)]
TRAIN=list(product(CAL,QUOTES))


def training_model():
    envs=[setup('US',d,e,b) for (d,e),b in TRAIN]
    mu=tuple(np.mean(x,axis=0) for x in zip(*envs))
    for x in envs:np.testing.assert_allclose(x[-1],mu[-1],atol=1e-12)
    return mu


def fit():
    import closure_mdp_gpu as m
    import closure_ppo_gpu as algo
    import economic_uncertainty as eu
    # Reuse verified model table builder in GPU kernel shape; independently
    # compare to the screening model on valid actions before launching fits.
    average=eu.average([eu.tables(d,e,b) for (d,e),b in TRAIN])
    mu=training_model()
    a=np.broadcast_to(ok[None,:,None,:,None],average[0].shape)
    for x,y in zip(average[:2],mu[:2]):
        np.testing.assert_allclose(x[a],np.broadcast_to(y[:,:,None,:,:],x.shape)[a],atol=1e-12)
    np.testing.assert_allclose(average[-1],mu[-2],atol=1e-12)
    m.cash,m.serv,m.profitA,m.profitB,m.COST=average
    m.tables=lambda *a,**kw:average
    dev=algo.Device();begin=time.monotonic()
    config={'seeds':OLD,'train':[[d,e,b] for (d,e),b in TRAIN],'active_per_fit':algo.nactive*algo.UPDATES,'device':dev.dev.name,'kernel_seconds':0,'wall_seconds':0,'condition':'expected rewards over fixed screening calibration support; original categorical PPO'}
    print(config,flush=True)
    for seed in OLD:
        for arm,idx in [('late',mapping('late')),('B',map_first('B'))]:
            file=OUT/f'{arm}_{seed}.npz'
            if file.exists():raise FileExistsError(file)
            ts=time.monotonic();z,v,p,h=algo.train(seed,False,dev,idx)
            np.savez_compressed(file,logits=z,critic=v,policy=p,history=h)
            print('Fit',seed,arm,h[-1],'seconds',time.monotonic()-ts,flush=True)
    config.update(kernel_seconds=dev.sec,wall_seconds=time.monotonic()-begin)
    (OUT/'training.json').write_text(json.dumps(config,indent=2))


def shifted(arm,seed):
    idx=mapping('late') if arm=='late' else map_first('B')
    with np.load(OUT/f'{arm}_{seed}.npz') as z:
        pol=z['policy'];logits=z['logits'];history=z['history']
    np.testing.assert_array_equal(pol.ravel(),pol.ravel()[idx])
    np.testing.assert_array_equal(np.where(ok[(idx//3)%6],logits[idx],-np.inf).argmax(1),pol.ravel())
    assert np.array_equal(history[-1,:2],[274,7854210])
    return np.eye(5)[pol],history


def branches(seed,which,base):
    cont=[load_arm(a,seed) if which=='nominal' else shifted(a,seed)[0] for a in ['late','B']]
    menu=[base]
    for p in cont:
        for action in range(5):
            policy=p.copy();policy[0]=np.eye(5)[action];policy[0,:,~ok[:,action],:]=np.eye(5)[0]
            menu.append(policy)
    flow=np.stack([propagate(p) for p in menu]);eq,rhs=EQUAL['late']
    for f in flow:np.testing.assert_allclose(eq@f,rhs,atol=1e-9,rtol=0)
    return flow


def run():
    from access_floor import accounting
    mod=models();avg=accounting(training_model())
    config=json.loads((OUT/'training.json').read_text())
    assert config['seeds']==OLD and config['active_per_fit']==7854210 and config['train']==[[d,e,b] for (d,e),b in TRAIN]
    rows=[];rules=[];train=[]
    previous=pd.read_csv(D/'staff_value/ablation.csv',dtype={'seed':str})
    for seed in OLD:
        base=load_arm('late',seed)
        for arm in ['late','B']:
            policy,h=shifted(arm,seed)
            score=values(avg,np.stack([propagate(policy)]))[0].mean()
            np.testing.assert_allclose(score,h[-1,2],atol=1e-9)
            train.extend([[seed,arm,int(step),int(count),v] for step,count,v in h])
        for which in ['nominal','shifted']:
            flows=branches(seed,which,base)
            for b in QUOTES:
                val={k:values(v,flows) for k,v in mod[b].items()};cal=[val[k] for k in CAL]
                for floor in ('delayed','none','blind'):
                    blind,_=select(cal,False,None,floor='none' if floor=='none' else 'delayed')
                    for arm,occ,rel in ARMS:
                        choice,labels=select(cal,occ,rel,floor=floor,blind_choice=blind if floor=='blind' else None)
                        if arm=='neither':np.testing.assert_array_equal(choice,blind)
                        for i,(bl,sl) in enumerate(labels):
                            for j in range(3):rules.append([seed,which,b,floor,arm,bl,sl,j,choice[i,j]])
                        for split,grid in [('cal',CAL),('test',TEST)]:
                            for d,e in grid:
                                m=measure(val[(d,e)],d,occ,rel,choice,rel,blind)
                                if split=='cal' and floor=='delayed':assert m['label_losses']==0
                                if split=='cal' and floor=='blind':assert m['blind_label_losses']==0
                                rows.append(dict(seed=seed,menu=which,build=b,floor=floor,arm=arm,sample=split,deploy=d,extra=e,**m))
    r=pd.DataFrame(rows)
    idx=['seed','menu','build','floor','sample','deploy','extra']
    q=r[r.arm=='neither'].set_index(idx);r=r.join(q[['npv','service']],on=idx,rsuffix='_blind');r['increment']=r.npv-r.npv_blind;r['service_increment_pp']=100*(r.service-r.service_blind)
    # Reconstruct original experiment exactly on matched seeds before comparing.
    t=r[r.menu=='nominal'].copy();keys=[k for k in idx if k!='menu']+['arm']
    previous=previous[previous.seed.isin(map(str,OLD))].copy();previous.seed=previous.seed.astype(np.int64)
    left=t.set_index(keys).sort_index();right=previous.set_index(keys).sort_index()
    cols=['npv','gain','increment','service','context_losses','label_losses','blind_context_losses']
    pd.testing.assert_frame_equal(left[cols],right[cols],check_dtype=False,atol=1e-9,rtol=1e-8)
    interaction=r.pivot(index=idx,columns='arm',values='npv').reset_index()
    interaction['interaction']=interaction.both80-interaction.occupancy-interaction.staff80+interaction.neither
    sumvals=r.groupby(['menu','sample','floor','arm']).agg(npv=('npv','mean'),increment=('increment','mean'),gain=('gain','mean'),service=('service','mean'),violations=('context_losses',lambda x:int((x>0).sum())),blind_violations=('blind_context_losses',lambda x:int((x>0).sum()))).reset_index()
    records=[]
    for (menu,sample,floor),x in interaction.groupby(['menu','sample','floor']):
        by=x.groupby(['build','deploy','extra']).interaction.mean();seed=x.groupby('seed').interaction.mean()
        records.append([menu,sample,floor,x.interaction.mean(),by.min(),by.max(),int((by>1e-9).sum()),int((by< -1e-9).sum()),int((seed>1e-9).sum())])
    inter=pd.DataFrame(records,columns='menu sample floor interaction min_setting max_setting positive_settings negative_settings positive_seeds'.split())
    rr=pd.DataFrame(rules,columns='seed menu build floor arm occupancy staff rho branch'.split())
    return {'values':r,'rules':rr,'interaction':interaction,'summary':sumvals,'interaction_summary':inter,'training':pd.DataFrame(train,columns='seed arm update active_transitions mean_npv'.split())}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args();OUT.mkdir(exist_ok=True)
    if a.train:
        assert not a.verify
        fit()
    res=run()
    for name,table in res.items():
        file=OUT/(name+'.csv')
        if a.verify:pd.testing.assert_frame_equal(pd.read_csv(file),table,check_dtype=False,check_names=False,atol=1e-9,rtol=1e-8)
        else:table.to_csv(file,index=False,float_format='%.13g')
    print(res['summary'].to_string(index=False),flush=True)
    print(res['interaction_summary'].to_string(index=False),flush=True)
    print('Verified' if a.verify else 'Wrote',len(res),'tables',flush=True)


if __name__=='__main__':main()



