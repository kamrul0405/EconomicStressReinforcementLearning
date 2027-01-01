"""Paired training-seed and administrative-group uncertainty. Exploratory, not market uncertainty."""
import json,argparse
import numpy as np,pandas as pd
from scarcity_env import O,ARMS,SEEDS
from scarcity_eval import record

def main(verify):
    files=[O,O/'constant',O/'anneal']
    logs=[json.loads((f/'run.json').read_text()) for f in files]
    same=[pd.read_csv(f/'by_group.csv') for f in files[1:]]
    a,b=same
    Data=pd.concat([a.assign(mode='constant'),b.assign(mode='anneal')])
    raw=pd.concat([pd.read_csv(f/'scores.csv').assign(mode=m) for f,m in zip(files,['pilot','constant','anneal'])])
    info=[]
    for ix,r in enumerate(logs):
        print(r['updates'],r['seconds'],sum(r['active_decisions']))
        assert r['arms']==ARMS and r['seeds']==SEEDS
    print('TOTAL',sum(r['replayed_site_months'] for r in logs),sum(sum(r['active_decisions']) for r in logs))
    for (test,mode,it,rule),d in raw.groupby(['test','mode','updates','rule']):
        base=raw[(raw.test==test)&(raw['mode']==mode)&(raw.rule=='buy')].cost.sum()
        by=d.groupby('seed').cost.sum()
        info.append([test,mode,it,rule,d.windows.iloc[0],100*(1-by.mean()/base),100*(1-by.max()/base),100*(1-by.min()/base),
                     d.emergency_pct.mean(),int((d.loc[d.cap==1,'buy_pct']>99.999999).sum())])
    learning=pd.DataFrame(info,columns='test schedule update rule windows saving worst best emergency_pct full_buy'.split())
    perfect=pd.read_csv(O/'perfect.csv')
    checks=[]
    for name,d in Data.groupby('test'):
        p=perfect[perfect.test==name]
        floor=p.oracle.sum();purchase=p.purchase.sum()
        g=d.groupby(['mode','rule','parent','seed']).cost.sum()
        def matrix(schedule,rule):
            x=g.loc[(schedule,rule)].unstack().to_numpy()
            return np.broadcast_to(x,(len(x),6))
        y=matrix('anneal','informed')
        target=y.sum(0).mean()
        rng=np.random.default_rng(2191)
        n=len(y)
        # Resample paired seeds and whole administrative codes independently.
        G=rng.multinomial(n,np.full(n,1/n),size=5000)
        S=rng.multinomial(6,np.ones(6)/6,size=5000)
        sim=lambda t:((G@t)*S).sum(1)
        for base in ['constant','ordinary','masked','threshold','fitted_Q','simple','buy']:
            z=matrix('constant','informed') if base=='constant' else matrix('anneal',base)
            if base=='buy': np.testing.assert_allclose(z.sum(0),purchase)
            assert min(y.sum(0).min(),z.sum(0).min())>=floor-.001
            avg=100*(1-target/z.sum(0).mean())
            lo,hi=np.quantile(100*(1-sim(y)/sim(z)),[.025,.975])
            checks.append([name,base,avg,lo,hi,int((y.sum(0)<z.sum(0)-1e-6).sum()),100*(purchase-target)/(purchase-floor)])
    table=pd.DataFrame(checks,columns='test comparator saving_pct lo hi wins share_of_foresight_pct'.split())
    record('joint',table,verify);record('budgets',learning,verify)
    print(table.round(3).to_string(index=False))
    print(learning.query("rule=='informed' and update==3600").round(2).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
