"""Rebuild the final schedule tables and validate matched weights from plain cash arithmetic."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np
from math import comb
from network_gate import path
D=Path('results/network')
def cash_plans():
    f=pd.read_csv(D/'approval.csv')
    s=pd.read_csv(D/'approval_states.csv')
    ix='aligned delay correlation capex line divisions review preauth'.split()
    states={k:v for k,v in s.groupby(ix)}
    assert len(states)==len(f)
    for k,d in f.groupby(ix):
        a,delay,rho,capx,cap,n,t,allow=k
        schedules=states[k]
        assert len(schedules)==n+1
        prior=None;exp=0;worst=0
        for z in schedules.itertuples():
            prob=(1-rho)*comb(n,z.late)*.2**z.late*.8**(n-z.late)+rho*(.8*(z.late==0)+.2*(z.late==n))
            assert np.isclose(prob,z.probability)
            order=np.zeros(25)
            for v in z.schedule.split(';'):
                m,qty=map(int,v.split(':'));order[m]=qty
            assert order.sum()==25*n and order[0]==d.launch.item()*n/4
            if prior is not None:assert np.array_equal(order[:t],prior)
            prior=order[:t]
            if not allow:assert prior[1:].sum()==0
            end=144 if a else 120
            mean=np.zeros(end+1);bad=mean.copy()
            for j in np.where(order>0)[0]:
                on,late=[curves[j,b,delay][:end+1] for b in (0,1)]
                p=z.late/n if j==0 else .2
                mean+=order[j]*((1-p)*on+p*late)
                bad+=order[j]*(((1-p)*on+p*late) if j==0 else np.minimum(on,late))
            val=np.diff(mean,prepend=0)@((1.12)**(-np.arange(end+1)/12))
            assert -bad.min()<=cap*n/4+1e-6
            np.testing.assert_allclose([val,-bad.min()],[z.value,z.peak],atol=1e-6)
            worst=max(worst,-bad.min());exp+=val*prob
        np.testing.assert_allclose([4*exp/n,4*worst/n],[d.npv.item(),d.peak.item()],atol=1e-6)
    print('Reconciled',len(f),'policies and',len(s),'state schedules')
def trigger_audit(tag='trigger'):
    z=pd.read_csv(D/'uncertainty.csv')
    y=pd.read_csv(D/(tag+'.csv'))
    v=z.merge(y,on='sample',validate='one_to_one')
    assert len(v)==864
    for r in v.itertuples():
        a=np.arange(145)[None,:]-np.arange(25)[:,None]
        # Independent 25-row cumulative model; no optimiser or training routine.
        pair=[]
        for h in (6,6+r.delay):
            age=a-h
            start=-4.*(a==0)
            carry=-r.carry*((a>0)&(age<=0))
            net=-.4/144*np.maximum(0,12-age)*(age>=1)
            mature=(r.ebitda*r.conversion/144)*np.minimum(12,np.maximum(0,age-12))
            pair.append(np.where(a<=120,start+carry+net+mature,0).cumsum(1))
        on,late=pair
        pred=0;peak=0
        for k in range(5):
            prob=(1-r.common)*comb(4,k)*r.late**k*(1-r.late)**(4-k)+r.common*((1-r.late)*(k==0)+r.late*(k==4))
            order=np.zeros(25)
            for part in (r.calm if k<2 else r.stress).split(';'):
                j,m=map(int,part.split(':'));order[j]=m
            if k==0:unconditional=order[:6]
            assert order.sum()==100 and np.array_equal(unconditional,order[:6])
            first=order[0]*((4-k)*on[0]+k*late[0])/4
            v1=first+order[1:]@np.minimum(on[1:],late[1:])
            peak=max(peak,-v1.min())
            v2=first+order[1:]@((1-r.late)*on[1:]+r.late*late[1:])
            pred+=prob*(np.diff(v2,prepend=0)@((1+r.rate)**(-np.arange(145)/12)))
        assert peak<=r.line+1e-6
        np.testing.assert_allclose([pred,peak],[r.rule,r.peak],atol=1e-6)
    print('Reconciled',len(v),'binary mandates, including common-shock weights')
if __name__=='__main__':
    curves={(j,b,h):path(j,b,h) for j in range(25) for b in (0,1) for h in (6,12)}
    cash_plans();trigger_audit();trigger_audit('guard')