"""Missed order deadlines. Ex-post sensitivity, not a refitted acquisition policy."""
import argparse
import numpy as np
import pandas as pd
from sequential_reports import entries,menu,score,CAL,TEST,QUOTES,OLD,NEW,models,branches,values,D
OUT=D/'case_balance'
FEE=.00025

def lose_second(policies):
    q,m,gross,first=policies['adaptive']
    fallback=q.copy()
    for j,order in enumerate(first):
        # If both were purchased unconditionally they were ordered together.
        if order not in ('start_B','start_S'):
            continue
        use='occupancy' if order=='start_B' else 'staff'
        fallback[:,j]=policies[use][0][:,j]
        unbought=m[:,j].sum(1)<2
        np.testing.assert_array_equal(fallback[unbought,j],q[unbought,j])
        # The fallback must not depend on the late label.
        if use=='occupancy':
            np.testing.assert_array_equal(fallback[::2,j],fallback[1::2,j])
        else:
            np.testing.assert_array_equal(fallback[:2,j],fallback[2:,j])
    return fallback,m,gross,first

def run():
    data=models()
    rows=[]
    for b in QUOTES:
        for seed in OLD+NEW+['DP']:
            lib=branches(seed,b)
            v={k:values(env,lib) for k,env in data[b].items()}
            policies=menu(entries([v[k] for k in CAL]),FEE,FEE)
            policies['miss']=lose_second(policies)
            for d,e in TEST:
                r={name:score(policies[name],v[d,e],d,.8,FEE,FEE,policies['neither'])
                   for name in ('adaptive','fixed','neither','both','miss')}
                assert abs(r['miss']['fees']-r['adaptive']['fees'])<1e-12
                rows.append(dict(seed=str(seed),build=b,deploy=d,extra=e,
                                 **{k:s['npv'] for k,s in r.items()},
                                 on_time_service=r['adaptive']['service'],late_service=r['miss']['service'],
                                 late_losses=r['miss']['blind_losses']))
    t=pd.DataFrame(rows)
    base=pd.read_csv(D/'sequential_reports/volatility.csv',dtype={'seed':str})
    base=base[base.path=='permanent']
    for name in ('adaptive','fixed','neither'):
        q=t.merge(base[base.rule==name],on=['seed','build','extra','deploy'],validate='one_to_one')
        assert len(q)==len(t)
        np.testing.assert_allclose(q[name],q.npv,atol=1e-10,rtol=0)
    out=[]
    for alg,x in [('PPO',t[t.seed!='DP']),('DP',t[t.seed=='DP'])]:
        for comparator in ('neither','fixed','both'):
            a=x.adaptive-x[comparator]
            b=x.miss-x[comparator]
            gap=(a-b).mean()
            crossing=-b.mean()/gap if abs(gap)>1e-12 else np.nan
            out.append(dict(algorithm=alg,comparator=comparator,always_in_time=a.mean(),
                            second_always_late=b.mean(),on_time_fraction_to_tie=crossing if 0<=crossing<=1 else np.nan,
                            at_90pct=.9*a.mean()+.1*b.mean(),at_75pct=.75*a.mean()+.25*b.mean(),
                            on_time_service=x.on_time_service.mean(),late_service=x.late_service.mean()))
    return {'cutoff':t,'deadline':pd.DataFrame(out)}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if not args.verify:OUT.mkdir(exist_ok=True,parents=True)
    s=run()
    for name,t in s.items():
        f=OUT/(name+'.csv')
        if args.verify: pd.testing.assert_frame_equal(t,pd.read_csv(f,dtype={'seed':str}),rtol=1e-9,atol=1e-10)
        else:t.to_csv(f,index=False,float_format='%.13g')
    print(s['deadline'].to_string(index=False))

