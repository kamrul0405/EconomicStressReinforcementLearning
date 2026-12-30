"""Public I-MED disclosure anchors + unmistakably hypothetical project cash-flow sensitivity.
Not actual I-MED forecasts, prices, debt terms, cash budgets, fair value or a recommendation.
"""
from pathlib import Path
import itertools,json
import numpy as np,pandas as pd
from scipy.optimize import brentq
O=Path('results/imed_case');O.mkdir(exist_ok=True,parents=True)
DEAL='https://www.jardines.com/newsroom/latest-news/strategy-and-our-portfolio/2026/announcement'
MED='https://www.jardines.com/content/dam/jardines/corporate/documents/investors/reports---presentations/2026/IMED%20-%20JM%20INVESTOR%20DAY%20PDF.pdf.downloadasset.pdf'
JMH='https://www.jardines.com/content/dam/jardines/corporate/documents/investors/reports---presentations/2026/JMH%20INVESTOR%20DAY%20PDF.pdf.downloadasset.pdf'
anchors=[
 ('Headline acquisition EV, A$bn',3.4,'Buyer announcement (incl. stake in Harrison.ai)',DEAL),
 ('Quoted core EV / adjusted EBITDA basis',11.5,'Forecast FY ending June 2026; Harrison.ai stake excluded by buyer',DEAL),
 ('Historical greenfield mature EBITDA / initial capex, %',34,'10 clinics; slide 14 management ROIC definition',MED+'#page=14'),
 ('Historical PET mature EBITDA / initial capex, %',29,'8 units; slide 14 management ROIC definition',MED+'#page=14'),
 ('Target greenfield Year 3 ROIC, %',28,'11 greenfield sites planned FY27-29F, slide 15',MED+'#page=15'),
 ('Target PET Year 3 ROIC, %',22,'10 PET units planned FY27-29F, slide 15',MED+'#page=15'),
 ('Acquisition funding equity, %',65,'Deal-level mix, not unit-level marginal financing terms',JMH+'#page=23'),
 ('Acquisition funding I-MED debt, %',35,'Deal-level mix, not unit-level marginal financing terms',JMH+'#page=23'),
 ('Group minimum new investment return, %',11,'Group target >11%, not project WACC disclosure',JMH+'#page=24'),
 ('FY23-25 maintenance capex, A$m',167,'Management pre-AASB16 basis slide 17',MED+'#page=17'),
 ('FY23-25 growth capex, A$m',129,'Rounded; total management slide reports A$295m',MED+'#page=17')]
pd.DataFrame(anchors,columns=['disclosed_metric','value','scope','source_url']).to_csv(O/'disclosures.csv',index=False)
HORIZON=120
# Unit capital at 1. Annual mature EBITDA/initial capex based on four public ratios.
# All below are model assumptions. No inference of actual patient-level costs or facility returns.
RATIOS={'PET target':.22,'PET historical':.29,'Greenfield target':.28,'Greenfield historical':.34}
BASE=dict(fixed=.20,maintenance=.03,wc=.06,tax=.25,discount=.11,initial_util=.20,interest=.07,term=60)
def project(ratio,ramp,debt=0.,fixed=.20,maintenance=.03,wc=.06,tax=.25,discount=.11,initial_util=.20,interest=.07,term=60):
 # At t0 initial 1 capex is paid, debt drawn if specified. Months 1..120 revenue ramp linearly.
 m=np.arange(1,HORIZON+1);util=initial_util+(1-initial_util)*np.minimum(m/ramp,1)
 # Mature contribution above fixed cost is ratio+fixed. Cash flow not a claim about actual revenue.
 ebitda=((ratio+fixed)*util-fixed)/12
 # Model working-capital investment scaled to utilisation; no release at model horizon.
 level=wc*util;dwc=np.diff(np.r_[0,level])
 maint=np.full(HORIZON,maintenance/12);depr=1/HORIZON
 # Explicit straight-line initial capex depreciation; assume no loss carryforward or tax benefit.
 repayment=np.where(m<=term,debt/term,0);opening=np.maximum(debt-(m-1)*debt/term,0);intpay=opening*interest/12
 cash_tax=tax*np.maximum(ebitda-depr-intpay,0)
 cash=ebitda-maint-dwc-cash_tax-intpay-repayment
 cf=np.r_[-(1-debt),cash];cum=np.cumsum(cf)
 discountf=(1+discount)**(np.arange(HORIZON+1)/12)
 npv=float((cf/discountf).sum());operating=np.r_[0,np.cumsum(cash)]
 reserve=max(0.,-float(operating.min()));sponsor=max(0.,-float(cum.min()))
 assert abs(sponsor-(1-debt+reserve))<1e-10 and abs(repayment.sum()-debt)<1e-10
 def f(i):return (cf/(1+i)**(np.arange(HORIZON+1)/12)).sum()
 try:irr=brentq(f,-.5,1.5)
 except ValueError:irr=np.nan
 return dict(npv=npv,irr=irr,peak_sponsor=sponsor,reserve_above_initial_equity=reserve,month_peak=int(np.argmin(cum)),mature_ebitda=ratio,cf=cf,cum=cum,util=util,ebitda=ebitda)
def static_grid():
 rows=[]
 for label,r in RATIOS.items():
  for ramp,debt,fixed,maint,disc in itertools.product(range(6,61,6),[0,.35,.60],[.10,.20,.30],[.02,.03,.05],[.08,.11,.14]):
   a=project(r,ramp,debt,fixed=fixed,maintenance=maint,discount=disc)
   rows.append(dict(metric_basis=label,ramp_months=ramp,debt_fraction=debt,fixed_cost=fixed,maintenance=maint,discount=disc,**{k:a[k] for k in ['npv','irr','peak_sponsor','reserve_above_initial_equity','month_peak','mature_ebitda']}))
 df=pd.DataFrame(rows);df.to_csv(O/'project_grid.csv',index=False);return df
PLAN={'All now':[0]*10,'Two every six months':list(map(int,np.repeat(np.arange(0,30,6),2))),'One every three months':list(range(0,30,3)),'Five then five':[0]*5+[18]*5}
def rollouts():
 rows=[];paths=[]
 for label,r in RATIOS.items():
  for ramp,debt in itertools.product([12,24,36,48,60],[0,.35,.60]):
   a=project(r,ramp,debt)
   for plan,launch in PLAN.items():
    cf=np.zeros(157)
    for t in launch:cf[t:t+HORIZON+1]+=a['cf']
    cum=cf.cumsum();pv=(cf/(1+BASE['discount'])**(np.arange(len(cf))/12)).sum()
    capacity=np.zeros(len(cf))
    for t in launch:capacity[t+1:t+HORIZON+1]+=a['util']
    # Each unit has identical 120-month life, no exit value; service proxies are utilisation-months, not procedures.
    assert abs(pv-a['npv']*sum((1+BASE['discount'])**(-t/12) for t in launch))<1e-10
    rows.append(dict(metric_basis=label,ramp_months=ramp,debt_fraction=debt,plan=plan,npv=pv,peak_sponsor=max(0,-cum.min()),month_peak=int(cum.argmin()),pv_utilisation_months=(capacity/(1+BASE['discount'])**(np.arange(len(cf))/12)).sum()))
    if label in ['PET target','PET historical'] and debt==.35 and ramp in [12,24,36,60]:
     paths.extend([dict(metric_basis=label,ramp_months=ramp,plan=plan,month=t,cumulative_cash=x,active_utilisation=capacity[t]) for t,x in enumerate(cum)])
 df=pd.DataFrame(rows);df.to_csv(O/'rollout_summary.csv',index=False);pd.DataFrame(paths).to_csv(O/'rollout_paths.csv',index=False)
 return df
def reverse():
 rows=[]
 for label,r in RATIOS.items():
  for debt in [0,.35,.60]:
   for reserve in [.02,.05,.10,.15,.20]:
    vals=np.array([project(r,m,debt)['reserve_above_initial_equity'] for m in range(1,97)])
    npvs=np.array([project(r,m,debt)['npv'] for m in range(1,97)])
    # Enumerate the feasible grid; early working-capital investment can make reserve nonmonotonic.
    # A maximum feasible duration is not proof every shorter duration is feasible.
    get=lambda z:int(np.max(np.where(z)[0])+1) if z.any() else 0
    rows.append(dict(metric_basis=label,debt_fraction=debt,reserve=reserve,max_ramp_months_financeable=get(vals<=reserve+1e-10),max_ramp_months_npv_positive=get(npvs>=0),max_ramp_months_both=get((vals<=reserve+1e-10)&(npvs>=0)),grid_max_months=96,financeable_count=int((vals<=reserve+1e-10).sum()),both_count=int(((vals<=reserve+1e-10)&(npvs>=0)).sum()),nonmonotone_reserve=bool((np.diff(vals)<-1e-10).any())))
 df=pd.DataFrame(rows);df.to_csv(O/'reverse_thresholds.csv',index=False);return df
def break_even_economics():
 rows=[]
 for label,r in RATIOS.items():
  for ramp,debt,disc in itertools.product([6,12,18,24,36,48,60],[0,.35,.60],[.08,.11,.14]):
   a=project(r,ramp,debt,discount=disc)
   required_terminal=max(0,-a['npv']*(1+disc)**(HORIZON/12))
   fn=lambda q:project(q,ramp,debt,discount=disc)['npv']
   breakeven=brentq(fn,.001,2.)
   np.testing.assert_allclose(fn(breakeven),0,atol=1e-9)
   rows.append(dict(metric_basis=label,ramp_months=ramp,debt_fraction=debt,discount=disc,required_terminal_net_cash=required_terminal,minimum_mature_ebitda_ratio=breakeven,disclosed_ratio=r,npv=a['npv'],reserve_above_initial_equity=a['reserve_above_initial_equity']))
 df=pd.DataFrame(rows);df.to_csv(O/'break_even_economics.csv',index=False);return df
if __name__=='__main__':
 g=static_grid();r=rollouts();d=reverse();be=break_even_economics();(O/'protocol.json').write_text(json.dumps(dict(horizon_months=HORIZON,ratios=RATIOS,unit_capex=1,assumptions=BASE,launch_months=PLAN,interpretation='Illustrative unit project and 10 identical sites; public group transaction mix and mature EBITDA ratios are disclosure anchors only. No actual marginal unit capital, working capital, financing terms, EBITDA ramp, valuation, or default inference.'),indent=2))
 print(g[(g.metric_basis=='PET target')&(g.debt_fraction==.35)&(g.fixed_cost==.20)&(g.maintenance==.03)&(g.discount==.11)][['ramp_months','npv','irr','reserve_above_initial_equity']].to_string(index=False));print(r[(r.metric_basis=='PET target')&(r.debt_fraction==.35)&(r.ramp_months.isin([12,36,60]))].to_string(index=False));print(d[(d.metric_basis=='PET target')&(d.debt_fraction==.35)].to_string(index=False))
