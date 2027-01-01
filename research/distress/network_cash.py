"""Test the cash-conversion interpretation on annual filings, not stock returns."""
from network_budget import D,save
import pandas as pd,numpy as np,argparse
from pathlib import Path
def read():
    x=pd.concat([pd.read_csv(Path("results")/folder/"ytd_audit.csv") for folder in ("market","market_challenge")])
    x=x[x.q==4].sort_values(['ticker','end']).reset_index(drop=True)
    # Annual total per RadNet 2012 10-K, net service fee revenue, accession
    # 0001019687-13-000862. The generic Revenues entry is not the total.
    flagged=(x.ticker=='RDNT')&(x.accession=='0001019687-13-000862')
    assert flagged.sum()==1 and x.loc[flagged,'sales'].iloc[0]==85036000
    x.loc[flagged,'sales']=647153000
    x.loc[flagged,'sales_tag']='HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts'
    assert pd.read_csv('results/market/features.csv').query('ticker=="RDNT"').period.min()>'2015-01-01'
    assert not x.duplicated(['ticker','end']).any()
    x['group']=np.where(x.basket.isin(['rep_care','hospitals','provider_services_diagnostics']),'care','other')
    x['m']=100*(x.ocf-x.spend)/x.sales
    x['c']=100*x.ocf/x.sales;x['i']=100*x.spend/x.sales
    x['year']=x.end.str[:4].astype(int)
    x['dt']=pd.to_datetime(x.end)
    gv=x.groupby('ticker')
    x['change']=gv.m.diff(); x['cash']=gv.c.diff();x['release']=-gv.i.diff()
    x['target']=gv.m.shift(-1)
    x['known']=gv.filed.shift(-1)
    x['before']=gv.accession.shift(1);x['after']=gv.accession.shift(-1)
    x['tags']=(x.spend_tag==gv.spend_tag.shift())&(x.sales_tag==gv.sales_tag.shift())&(x.ocf_tag==gv.ocf_tag.shift())
    x['tags']=x.tags&(gv.spend_tag.shift(-1)==x.spend_tag)&(gv.sales_tag.shift(-1)==x.sales_tag)&(gv.ocf_tag.shift(-1)==x.ocf_tag)
    ok=gv.dt.diff().dt.days.between(350,380)&(-gv.dt.diff(-1).dt.days).between(350,380)
    d=x[ok&(x.filed<x.known)&(gv.filed.shift()<x.filed)].copy()
    np.testing.assert_allclose(d.cash+d.release,d.change,atol=1e-8)
    return d
def fit(tr,z,fields):
    X=tr[fields].to_numpy(float);x=z[fields].to_numpy(float)
    b=np.linalg.lstsq(np.column_stack((np.ones(len(tr)),X)),tr.target-tr.m,rcond=None)[0]
    return z.m.iloc[0]+b[0]+(x@b[1:])[0],b
def run(verify):
    f=read();out=[]
    for _,r in f[f.year.between(2017,2024)].iterrows():
        z=f.loc[[r.name]]
        # Strictly earlier public filings only. Separate same-sector & held-company models.
        a=f[(f.known<r.filed)&(f.group==r.group)]
        for leave in [0,1]:
            tr=a[a.ticker!=r.ticker] if leave else a
            assert len(tr)>20 and tr.known.max()<r.filed
            flat,_=fit(tr,z,['change']);split,b=fit(tr,z,['cash','release'])
            out.append([r.group,r.ticker,r.year,r.before,r.accession,r.after,r.filed,r.known,leave,len(tr),tr.known.max(),
                        int(r.tags),r.cash,r.release,r.change,r.m,r.target,flat,split,r.m-.5*r.change,*b])
    d=pd.DataFrame(out,columns='sector ticker year before accession after filed known holdout n_train cutoff stable cash release change current actual unsplit split halfway intercept cash_slope release_slope'.split())
    save(d,'cash_forecasts',verify)
    rows=[];rng=np.random.default_rng(3819)
    for (group,leave),p in d.groupby(['sector','holdout']):
        for label,h in [('all',p),('same_tags',p[p.stable==1]),('no_pandemic_years',p[~p.year.isin([2019,2020,2021])]),('last_three',p[p.year>=2022])]:
            for name in ['current','unsplit','halfway','split']:
                err=(h[name]-h.actual).abs()
                alt=(h.split-h.actual).abs()
                agg=(err-alt).groupby(h.ticker).agg(['sum','size']).values
                w=rng.multinomial(len(agg),np.ones(len(agg))/len(agg),10000)
                lo,hi=np.quantile((w@agg[:,0])/(w@agg[:,1]),[.025,.975])
                rows.append([group,leave,label,len(h),len(agg),name,err.mean(),err.median(),err.mean()-alt.mean(),lo,hi,(agg[:,0]>0).sum()])
    g=pd.DataFrame(rows,columns='sector holdout subset n firms method mae median improvement low high improved_firms'.split())
    save(g,'cash_errors',verify)
    print(g.query("subset=='all' and holdout==1").round(4).to_string(index=False))
    print(d.query("sector=='care' and holdout==1")[['cash_slope','release_slope']].describe())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');run(p.parse_args().verify)