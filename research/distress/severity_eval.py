"""Exact sensitivity of fixed routing policies to error severity, not to accuracy alone."""
import argparse
import numpy as np
import pandas as pd
from severity_train import rs, rn, p, OUT, SEED
from route_signal import m, ru, eu
B=len(rs.ANCHORS)
def load(seed):
    if seed == 'DP':
        tabs=rs.by_bin()
        return [eu.policies(eu.average(tabs)),*map(eu.policies,tabs),*map(eu.policies,rn.conditional_tables()[0])]
    paths=([OUT/f'{label}_{seed}.npz' for label in ('hidden','clean','aware')] if seed==SEED else
           [rs.O/f'budget5_obs{i}_seed{seed}.npz' for i in (0,1)]+[rn.O/f'noise_aware_seed{seed}.npz'])
    h,c,a=[np.load(f)['policy'] for f in paths]
    split=lambda x:x.reshape(m.H,B,m.K,m.A,m.R).swapaxes(0,1)
    return [h,*split(c),*split(a)]
def main(verify):
    seeds=[*p.SEEDS,SEED,'DP']
    assert SEED not in p.SEEDS and len(rs.TEST)==640
    policies=np.stack([x for s in seeds for x in load(s)])
    raw=[]
    for share in rs.TEST_ROUTES:
        b,ok,adj=rs.signal_weights(share)
        # For fixed actions, all economics share identical transition probabilities.
        # Thus expected return commutes with averaging cash and costs.
        tables=[ru.tables(*e,share) for e in eu.TEST]
        def evaluate(tab):
            return np.mean([ru.evaluate_many(tab,k,policies)[:,0] for k in range(m.K)],axis=0)
        v=evaluate(eu.average(tables))
        if share==rs.TEST_ROUTES[0]:
            np.testing.assert_allclose(v,np.mean(list(map(evaluate,tables)),axis=0),atol=1e-10)
        for s,x in zip(seeds,v.reshape(len(seeds),1+2*B)):
            for family,u in zip(['clean','aware'],[x[1:B+1],x[B+1:]]):
                for law,w in [('adjacent',adj),('uniform',(1-ok)/(B-1))]:
                    assert w[b]==0 and np.isclose(w.sum(),1)
                    raw.append([share,s,family,law,x[0],u[b],u@w])
    d=pd.DataFrame(raw,columns=['share','seed','policy','error','hidden','correct','incorrect'])
    out=[]
    for name,group in [('original',p.SEEDS),('fresh',[SEED]),('pooled',[*p.SEEDS,SEED]),('DP',['DP'])]:
        for (policy,law),g in d[d.seed.isin(group)].groupby(['policy','error']):
            a=g.groupby('seed')[['hidden','correct','incorrect']].mean()
            h,c,w=a.mean()
            assert c>w
            advantage=(a.correct+a.incorrect)*.5-a.hidden
            out.append([name,policy,law,h,c,w,(h-w)/(c-w),advantage.mean(),int((advantage>0).sum()),len(group)])
    z=pd.DataFrame(out,columns=['sample','policy','error','hidden','correct','incorrect','threshold_unclipped','gain_at_half','wins_at_half','n'])
    old=z[(z['sample']=='original')&(z.error=='adjacent')].sort_values('policy')
    np.testing.assert_allclose(old.threshold_unclipped,[.398,.572],atol=.0005)
    for file,frame in [('detail',d),('summary',z)]:
        path=OUT/f'{file}.csv'
        if verify:
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(__import__('io').StringIO(frame.to_csv(index=False))),atol=1e-10,rtol=1e-10)
        else:
            frame.to_csv(path,index=False)
    print(z.to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
