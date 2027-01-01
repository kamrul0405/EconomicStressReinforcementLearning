"""Exact liquidity stress for a hypothetical diagnostic rollout, in $m.
No assumed site has any link to a particular NHS record or issuer project."""
import itertools,math,argparse
import numpy as np
import pandas as pd
from pathlib import Path
O=Path('results/scarcity/activation')
def stream(start,late,ebitda=2,conversion=.6,rate=.12,months=120,carry=.025,delay=6,equal_life=False):
    m=np.arange(months+1)
    opening=start+6+delay*late
    age=m-opening
    # Full capex at signing. Each preopening month has cash carry.
    cash=-4.*(m==start)-carry*((m>start)&(m<=opening))
    # Negative cash contribution tapers to zero at operating month 12.
    cash-=.4/12*np.where((age>=1)&(age<=12),1-age/12,0)
    # Annualised cash contribution reaches mature level at operating month 24.
    cash+=ebitda*conversion/12*np.clip((age-12)/12,0,1)
    if equal_life:cash[m>start+120]=0
    return cash
def tail(x,w,a=.95):
    order=np.argsort(x)
    x=x[order];w=w[order]
    return x[np.searchsorted(np.cumsum(w),a-1e-12)]
def model(starts,case,prob=.2,terminal=0,**kwargs):
    m=kwargs.get('months',120)
    r=kwargs.get('rate',.12)
    due=kwargs.get('ebitda',2)*kwargs.get('conversion',.6)
    n=5
    pos=np.arange(m+1)
    discounted=(1+r)**(-pos/12)
    base=np.stack([stream(t,0,**kwargs) for t in starts])
    diff=np.stack([stream(t,1,**kwargs) for t in starts])-base
    if case=='independent':
        k=np.array(list(itertools.product(range(6),repeat=5)))
        mass=np.array([math.comb(n,i)*prob**i*(1-prob)**(n-i) for i in range(6)])[k].prod(1)
    elif case=='wave':
        k=np.array(list(itertools.product((0,n),repeat=5)))
        mass=np.where(k==n,prob,1-prob).prod(1)
    else:
        k=np.array([[0]*5,[5]*5]);mass=np.array([1-prob,prob])
    cf=n*base.sum(0)+k@diff
    peak=np.maximum(0,-cf.cumsum(1).min(1))
    # Residual value multiple of annual converted cash, not EBITDA.
    cf[:,-1]+=terminal*25*due
    npv=cf@discounted
    expected=25*due*terminal*discounted[-1]+(n*(base+prob*diff).sum(0))@discounted
    np.testing.assert_allclose(mass.sum(),1)
    np.testing.assert_allclose(mass@npv,expected,atol=1e-8)
    assert abs(mass@(k.sum(1))-25*prob)<1e-8
    return [expected,tail(npv,mass,.05),mass@peak,tail(peak,mass),peak.max(),mass@(peak>110+1e-8),mass@(npv<0),mass@cf[:,1:25].sum(1)]
def main(verify):
    rows=[]
    for phase,starts in [('parallel',[0]*5),('phased',[0,6,12,18,24])]:
        for label,params in [('base',{}),('equal_life',dict(months=144,equal_life=True)),('low',dict(ebitda=1)),('high',dict(ebitda=3)),('slow_cash',dict(conversion=.4)),
            ('high_rate',dict(rate=.16)),('no_carry',dict(carry=0)),('residual',dict(terminal=3)),
            ('delay_12',dict(delay=12)),('long_horizon',dict(months=144)),('rare',dict(prob=.1)),('common',dict(prob=.35))]:
            for case in ['independent','wave','shared']:
                rows.append([phase,label,case,*model(starts,case,**params)])
    z=pd.DataFrame(rows,columns='phase scenario dependence mean_npv p05_npv mean_peak p95_peak max_peak prob_over110 prob_negative cash_months_1_24'.split())
    assert z.groupby(['phase','scenario']).mean_npv.std().max()<1e-8
    print(z.query("scenario in ['base','low','delay_12']").round(3).to_string(index=False))
    out=O/'rollout.csv'
    if verify:pd.testing.assert_frame_equal(z,pd.read_csv(out),atol=1e-8,rtol=1e-8)
    else:z.to_csv(out,index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
