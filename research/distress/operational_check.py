"""Staffing proxy falsification using CMS cost-report histories (see operational_check_plan.md)."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/operational_check'
COLS={
 'Provider CCN':'ccn','State Code':'state','CCN Facility Type':'type','Provider Type':'pt',
 'Fiscal Year Begin Date':'begin','Fiscal Year End Date':'end','Number of Beds':'beds',
 'Total Bed Days Available':'available','Total Days (V + XVIII + XIX + Unknown)':'days',
 'Total Discharges (V + XVIII + XIX + Unknown)':'discharges','Net Patient Revenue':'rev',
 'Net Income from Service to Patients':'op','FTE - Employees on Payroll':'fte',
 'Contract Labor: Direct Patient Care':'contract','Total Salaries From Worksheet A':'payroll',
 'Inpatient Total Charges':'inp','Outpatient Total Charges':'outp'}
def load(raw):
    parts=[]
    for item in json.loads((ROOT/'data/manifest.json').read_text()):
        if not item['file'].startswith('cost_'):continue
        p=raw/item['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],p
        parts.append(pd.read_csv(p,usecols=list(COLS),dtype={'Provider CCN':str}).rename(columns=COLS))
    assert len(parts)==14
    p=pd.concat(parts,ignore_index=True)
    for c in ['begin','end']:p[c]=pd.to_datetime(p[c],errors='coerce')
    for c in set(COLS.values())-{'ccn','state','type','begin','end'}:p[c]=pd.to_numeric(p[c],errors='coerce')
    p['year']=p.end.dt.year
    p['length']=(p.end-p.begin).dt.days+1
    p['margin']=p.op/p.rev
    p['occ']=p.days/p.available
    p['ccn']=p.ccn.str.zfill(6)
    p['vol']=365*p.discharges/p.length
    p=p[p.type.isin(['STH','CAH'])&(p.pt==1)&p.length.between(330,400)&(p.beds>0)&(p.available>0)
        &(p.discharges>0)&(p.rev>1e6)&p.margin.between(-1,1)&p.occ.between(0,1.1)].copy()
    p['distance']=abs(p.length-365)
    p=p.sort_values(['ccn','year','distance','end'],ascending=[True,True,True,False]).drop_duplicates(['ccn','year'])
    p=p.dropna(subset=['ccn','state'])
    p['staffing']=p.fte/p.beds
    p.loc[~p.staffing.between(.1,200),'staffing']=np.nan
    p['staff']=np.log(p.staffing)
    p['contract_share']=p.contract/(p.payroll+p.contract)
    p.loc[~p.contract_share.between(0,1)|(p.payroll<=0)|(p.contract<0),'contract_share']=np.nan
    p['outpatient']=p.outp/(p.inp+p.outp)
    p.loc[~p.outpatient.between(0,1)|(p.inp<0)|(p.outp<0),'outpatient']=np.nan
    p['logvol']=np.log(p.vol)
    p['logbeds']=np.log(p.beds)
    key=['ccn','year','state','type']
    prior=p[key+['end','occ','logvol','logbeds','staff','contract_share']].copy()
    prior.year+=1
    p=p.merge(prior,on=key,suffixes=('','_prev'),validate='one_to_one')
    p=p[(p.begin-p.end_prev)==pd.Timedelta(days=1)].copy()
    future=p[key+['begin','end','vol','margin']].copy()
    # Must draw target rows from the single-year set, not requiring a fourth year.
    # Future must have prior (which is the already qualified baseline), by construction.
    future.year-=1
    a=p.merge(future,on=key,suffixes=('','_next'),how='left',validate='one_to_one')
    a['complete']=(a.begin_next-a.end)==pd.Timedelta(days=1)
    coverage=a.groupby(['year','type']).complete.agg(['size','sum']).reset_index()
    a=a[a.complete].copy()
    assert (a.end_prev<a.begin).all() and (a.end<a.begin_next).all() and not a.duplicated(key).any()
    a['target_year']=a.end_next.dt.year
    a['target_growth']=(a.vol_next>1.05*a.vol).astype(int)
    a['target_loss']=(a.margin_next-a.margin<-.01).astype(int)
    for feature,nm in [('logvol','volume_growth'),('logbeds','bed_growth'),('occ','occ_change'),
                       ('staff','staff_change'),('contract_share','contract_change')]:
        a[nm]=a[feature]-a[feature+'_prev']
    a['occ2']=a.occ**2
    a['cah']=(a.type=='CAH').astype(float)
    return a,coverage
base=['cah','logvol','volume_growth','margin','outpatient','logbeds','bed_growth']
capacity=base+['occ','occ2','occ_change']
staff=['staff','staff_change']
contract=['contract_share','contract_change']
MODELS={'history':base,'capacity':capacity,'staff_only':base+staff,'staff':capacity+staff,'expanded':capacity+staff+contract}
def scores(a):
    metrics=[];counts=[]
    for endpoint in ['growth','loss']:
        f=a if endpoint=='growth' else a[a.target_growth==1]
        for case,d in [('all',f),('reported_staff',f[f[staff].notna().all(axis=1)]),
                       ('reported_contracts',f[f[staff+contract].notna().all(axis=1)])]:
            tr=d[d.target_year<=2020].copy()
            te=d[d.target_year.between(2023,2024)].copy()
            assert tr.end_next.max()<te.begin.min(),(tr.end_next.max(),te.begin.min())
            y='target_'+endpoint
            counts.append([endpoint,case,len(tr),len(te),te.ccn.nunique(),te[y].mean(),
                           te.staff.notna().mean(),te.staff_change.notna().mean(),te.contract_share.notna().mean(),
                           te.contract_change.notna().mean()])
            te['frequency']=te.type.map(tr.groupby('type')[y].mean())
            assert te.frequency.notna().all()
            for model,cols in MODELS.items():
                pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                pipe.fit(tr[cols],tr[y])
                te[model]=pipe.predict_proba(te[cols])[:,1]
            for subset,g in [('all',te),('low_occ',te[te.occ<.75]),('high_occ',te[te.occ>=.75]),
                             *[(str(k),v) for k,v in te.groupby('target_year')],*list(te.groupby('type'))]:
                if len(g)<2:continue
                states=sorted(g.state.unique())
                W=np.random.default_rng(42101).multinomial(len(states),np.ones(len(states))/len(states),10000)
                for model in ['frequency',*MODELS]:
                    err=(g[model]-g[y])**2
                    diff=(g['capacity']-g[y])**2-err
                    sums=g.assign(delta=diff).groupby('state').delta.agg(['sum','size']).reindex(states)
                    lo,hi=np.percentile((W@sums['sum'].values)/(W@sums['size'].values),[2.5,97.5])
                    metrics.append([endpoint,case,subset,model,len(g),g.ccn.nunique(),len(states),g[y].mean(),err.mean(),
                                    roc_auc_score(g[y],g[model]),diff.mean(),lo,hi])
    return pd.DataFrame(metrics,columns='endpoint case subset model n providers states prevalence brier auc gain low high'.split()),pd.DataFrame(counts,columns='endpoint case training test providers prevalence payroll_level payroll_change contract_level contract_change'.split())
def main(raw,verify):
    a,cover=load(raw)
    m,c=scores(a)
    if not verify:OUT.mkdir(parents=True,exist_ok=True)
    for n,d in [('coverage',cover),('counts',c),('scores',m)]:
        p=OUT/(n+'.csv')
        if verify:pd.testing.assert_frame_equal(d,pd.read_csv(p),check_dtype=False,rtol=1e-9,atol=1e-9)
        else:d.to_csv(p,index=False,float_format='%.12g')
    print(c.round(4).to_string(index=False))
    print(m[(m.case=='all')&m.subset.isin(['all','low_occ','high_occ'])].round(5).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=ROOT/'data')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    main(a.raw,a.verify)

