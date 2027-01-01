"""Reprice access, then re-optimise both timing choices. Never price a patient."""
from audit_information import setup, solve, save, forward, rhos, np, argparse, D, pd
from audit_precision import once

def main(verify):
    rows=[]
    for market in ['US','NHS']:
        cash,service,ot,reg,fees,demand=setup(market,.1,.34,.08)
        for w in np.arange(51)/50:
            env=(cash+w*service,service,ot,reg,fees,demand)
            value,policy,obs=solve(env,'reveal')
            trace=forward(env,policy,obs).reshape(3,4,-1).mean(1)
            delay=trace[:,2]; y=trace[:,3]; mass=trace[:,4]
            np.testing.assert_allclose(delay,value[:,15],atol=1e-9)
            for site in ('A','B'):
                v,q,_=once(env,site,1.)
                assert (v<=value[:,[1,2,4,8]].mean(1)+1e-9).all()
                for j,rho in enumerate(rhos):
                    rows.append([market,w,site,rho,v[j],delay[j],v[j]-w*q[j],delay[j]-w*y[j],q[j],y[j],mass[j]])
    s=save('access',rows,'market weight site rho early late early_npv late_npv early_service late_service mass',verify)
    for key,b in s.groupby(['market','site']):
        m=b.groupby('weight').mean(numeric_only=True)
        for timing in ['early','late']:
            assert (np.diff(m[timing+'_service'])>=-1e-9).all()
            m[timing+'_pct']=100*m[timing+'_service']/m.mass
        m['gap']=m.early-m.late
        print(key, m[['early_npv','late_npv','early_pct','late_pct','gap']].loc[[0,.06,.12,.14,.16,.2,.5,1]].to_string())
    t=pd.read_csv(D/'audit_value/timing.csv')
    for k in ['US','NHS']:
        a=t[t.market==k].groupby(['feedback','deploy','extra','build']).mean(numeric_only=True)
        gap=a.loc['none'].B-a.loc['reveal'].history
        print(k,'win tie lose',sum(gap>1e-9),sum(abs(gap)<=1e-9),sum(gap<-1e-9))
    p=pd.read_csv(D/'audit_value/policy.csv')
    q=p.groupby('arm').sum(numeric_only=True)
    print('PPO pooled service share',q.served/q.demand)
    d=p.groupby(['arm','seed']).npv.mean().unstack()
    assert (d.loc['B']>d.loc['late']).all()
    print(d.loc['B']-d.loc['late'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
