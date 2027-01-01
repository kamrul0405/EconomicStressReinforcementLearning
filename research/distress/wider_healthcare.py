"""Predefined annual healthcare operating-margin forecast panel. No price/consensus data."""
from pathlib import Path
import json,hashlib,gzip,sys,argparse,time,concurrent.futures
import pandas as pd,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
SECTORS={
    'provider_services_diagnostics':{'DVA':927066,'RDNT':790526,'DGX':1022079,'LH':920148,'EHC':785161,'ADUS':1468328},
    'managed_care':{'UNH':731766,'HUM':49071,'ELV':1156039,'CVS':64803,'CNC':1071739,'MOH':1179929},
    'devices':{'BSX':885725,'ABT':1800,'SYK':310764,'ISRG':1035267,'ZBH':1136869,'BDX':10795},
    'pharma':{'PFE':78003,'MRK':310158,'BMY':14272,'GILD':882095,'ABBV':1551152,'JNJ':200406}}
UNIVERSE={ticker:(sector,cik) for sector,val in SECTORS.items() for ticker,cik in val.items()}
OUT=Path('results/wider_healthcare')
DATA=Path('data/wider_healthcare')
REV=['Revenues','RevenueFromContractWithCustomerExcludingAssessedTax','SalesRevenueNet','RevenueFromContractWithCustomerIncludingAssessedTax','HealthCareOrganizationRevenue']
FIELDS={'rev':REV,'operating_income':['OperatingIncomeLoss'],'ocf':['NetCashProvidedByUsedInOperatingActivities'],'capex':['PaymentsToAcquirePropertyPlantAndEquipment'],'current_assets':['AssetsCurrent'],'current_liab':['LiabilitiesCurrent']}
BASE=['margin','delta_margin','rev_growth'];EXT=BASE+['cash_gap','capex_share','current_ratio']
CUTOFF='2026-12-30'
def download():
 import requests
 DATA.mkdir(parents=True,exist_ok=True)
 def save(t):
    sector,cik=UNIVERSE[t];url=f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010}.json';path=DATA/f'{t}.json.gz'
    if path.exists():return
    for attempt in range(3):
        try:
            response=requests.get(url,headers={'User-Agent':'Academic noncommercial research','Accept-Encoding':'gzip, deflate'},timeout=30)
            response.raise_for_status();o=response.json();assert int(o['cik'])==cik
            path.write_bytes(gzip.compress(response.content,mtime=0));print('retrieved',t,len(response.content),flush=True);return
        except Exception as e:print(t,type(e).__name__,str(e)[:100],flush=True);time.sleep(2+attempt)
    raise RuntimeError(t)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(save,UNIVERSE))
if __name__=='__main__' and '--download' in sys.argv:download()

def extract(pretax=False):
    rows=[];audit=[];manifest=[];omits=[]
    for t,(sector,cik) in UNIVERSE.items():
        f=DATA/f'{t}.json.gz'
        raw=gzip.decompress(f.read_bytes());d=json.loads(raw)
        assert int(d['cik'])==cik
        manifest.append([t,sector,cik,d.get('entityName'),hashlib.sha256(raw).hexdigest(),f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010}.json'])
        facts=d['facts']['us-gaap']
        revtags=['Revenues'] if sector=='managed_care' else REV
        fields={**FIELDS,'rev':revtags}
        if pretax:fields['operating_income']=['IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest','IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments']
        by={}
        # anchor annual report on revenue. Original first eligible annual accession; no amended reports.
        for tag in revtags:
            for x in facts.get(tag,{}).get('units',{}).get('USD',[]):
                if x.get('form')!='10-K' or not x.get('start') or not x.get('filed') or x['filed']>CUTOFF:continue
                lag=(pd.Timestamp(x['filed'])-pd.Timestamp(x['end'])).days
                length=(pd.Timestamp(x['end'])-pd.Timestamp(x['start'])).days+1
                if 0<lag<=120 and 330<=length<=400 and 2009<=int(x['end'][:4])<=2025:
                    by.setdefault(x['end'],[]).append((x['filed'],x['accn'],revtags.index(tag),tag,x))
        for end,candidates in sorted(by.items()):
            filed,acc,_,revtag,v=min(candidates,key=lambda a:a[:4])
            start=v['start'];year=int(end[:4])
            row=dict(ticker=t,sector=sector,year=year,start=start,end=end,filed=filed,accession=acc)
            missing=[]
            for field,tags in fields.items():
                accepted=[]
                for tag in tags:
                    for x in facts.get(tag,{}).get('units',{}).get('USD',[]):
                        if x.get('accn')!=acc or x.get('end')!=end or x.get('filed')!=filed:continue
                        if field.startswith('current_'):
                            if x.get('start'):continue
                        else:
                            if x.get('start')!=start:continue
                        accepted.append((tags.index(tag),tag,x['val']))
                if not accepted:
                    missing.append(field);continue
                rank=min(a[0] for a in accepted)
                match=[a for a in accepted if a[0]==rank]
                if len({x[2] for x in match})!=1:
                    missing.append(field);continue
                _,tag,val=match[0]
                row[field]=val
                audit.append([t,year,field,tag,val,start if not field.startswith('current_') else '',end,filed,acc,f'https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace("-","")}/'])
            if missing:
                omits.append([t,year,'missing/ambiguous: '+','.join(missing)])
            if any(k not in row for k in ['rev','operating_income']) or row['rev']<=0:
                continue
            rows.append(row)
    p=pd.DataFrame(rows).sort_values(['ticker','year','filed'])
    # Drop years with different fiscal closings or duplicate anchors. No selection on outcome.
    duplicates=p.duplicated(['ticker','year'],keep=False)
    omits.extend([[r.ticker,r.year,'multiple fiscal endpoints'] for r in p[duplicates].itertuples()])
    p=p[~duplicates].copy()
    return p,pd.DataFrame(audit,columns=['ticker','year','field','tag','value_usd','start','end','filed','accession','source_url']),pd.DataFrame(manifest,columns=['ticker','sector','cik','entity','sha256','source_url']),pd.DataFrame(omits,columns=['ticker','year','reason'])
def features(p):
    p=p.copy().set_index(['ticker','year'])
    rows=[]
    for (ticker,y),r in p.iterrows():
        if not all((ticker,k) in p.index for k in [y-2,y-1,y+1]):continue
        a,b,z=[p.loc[(ticker,k)] for k in [y-2,y-1,y+1]]
        if not a.filed<b.filed<r.filed<z.filed:continue
        periods=[a,b,r,z]
        if not all(330<=(pd.Timestamp(c.end)-pd.Timestamp(d.end)).days<=400 for d,c in zip(periods[:-1],periods[1:])):continue
        if not all(x.rev>0 for x in periods) or not np.isfinite(r.current_liab) or r.current_liab<=0:continue
        margin=lambda x:100*x.operating_income/x.rev
        row=dict(ticker=ticker,sector=r.sector,origin_year=y,target_year=y+1,origin_filed=r.filed,target_filed=z.filed,
            origin_accession=r.accession,target_accession=z.accession,actual=margin(z),margin=margin(r),trailing_mean=np.mean([margin(x) for x in [a,b,r]]),
            delta_margin=margin(r)-margin(b),rev_growth=100*(r.rev/b.rev-1),
            cash_gap=100*(r.ocf-r.operating_income)/r.rev,capex_share=100*r.capex/r.rev,current_ratio=r.current_assets/r.current_liab)
        rows.append(row)
    f=pd.DataFrame(rows).dropna(subset=['actual','trailing_mean']+EXT).reset_index(drop=True)
    assert np.isfinite(f[['actual']+EXT].to_numpy()).all()
    return f
def predict(f):
    out=[]
    for r in f[f.target_year.between(2022,2025)].itertuples():
        # expanding chronological fit; no target 2022+ used for model fitting.
        tr=f[(f.target_year<=2021)&(f.target_filed<r.origin_filed)&(f.target_year>=2013)]
        assert len(tr)>=40
        def design(d,cols):
            return pd.concat([d[cols].reset_index(drop=True),pd.get_dummies(d.sector).reindex(columns=list(SECTORS),fill_value=False).reset_index(drop=True).astype(float)],axis=1)
        preds={'unchanged':r.margin,'trailing3':r.trailing_mean,'half_shrinkage':(.5*r.margin+.5*r.trailing_mean)}
        for model,cols in [('baseline',BASE),('extended',EXT)]:
            fit=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(design(tr,cols),tr.actual)
            preds[model]=fit.predict(design(pd.DataFrame([r._asdict()]),cols))[0]
        for method,pred in preds.items():
            out.append([r.ticker,r.sector,r.origin_year,r.target_year,r.origin_filed,r.target_filed,r.origin_accession,r.target_accession,len(tr),method,r.actual,pred,abs(r.actual-pred)])
    return pd.DataFrame(out,columns=['ticker','sector','origin_year','target_year','origin_filed','target_filed','origin_accession','target_accession','train_n','method','actual','pred','abs_error'])
def summarize(p):
    s=p.pivot(index=['ticker','sector','target_year'],columns='method',values='abs_error').reset_index()
    out=[]
    rng=np.random.default_rng(1224)
    for kind,group,g in [('all','all',s),*[('sector',a,b) for a,b in s.groupby('sector')],*[('year',a,b) for a,b in s.groupby('target_year')]]:
        for method in ['unchanged','trailing3','half_shrinkage','baseline','extended']:
            diff=g[method]-g.baseline
            agg=g.assign(diff=diff).groupby('ticker').agg(sum=('diff','sum'),n=('diff','size'))
            idx=rng.integers(0,len(agg),size=(5000,len(agg)))
            boot=agg['sum'].to_numpy()[idx].sum(axis=1)/agg['n'].to_numpy()[idx].sum(axis=1)
            out.append([kind,group,method,len(g),g.ticker.nunique(),g[method].mean(),diff.mean(),*np.percentile(boot,[2.5,97.5]),(diff<0).mean(),(agg['sum']/agg['n']).mean()])
    return pd.DataFrame(out,columns=['group','level','method','n','issuers','mae','diff_vs_baseline','lo','hi','fraction_better','equal_issuer_diff'])
def main(verify):
    OUT.mkdir(parents=True,exist_ok=True)
    p,a,m,o=extract('--pretax' in sys.argv)
    f=features(p);pred=predict(f);summary=summarize(pred)
    coverage=pd.DataFrame([dict(ticker=t,sector=sector,annual_rows=int((p.ticker==t).sum()),features=int((f.ticker==t).sum()),holdout=int(((pred.ticker==t)&(pred.method=='baseline')).sum())) for t,(sector,cik) in UNIVERSE.items()])
    for name,d in [('annual_panel',p),('audit',a),('manifest',m),('omissions',o),('features',f),('predictions',pred),('summary',summary),('coverage',coverage)]:
        dest=OUT/f'{name}.csv'
        if verify:
            import io
            pd.testing.assert_frame_equal(pd.read_csv(dest),pd.read_csv(io.StringIO(d.to_csv(index=False))),atol=1e-9,rtol=1e-10)
        else:d.to_csv(dest,index=False)
    print(coverage.to_string(index=False));print(summary.to_string(index=False))
if __name__=='__main__' and '--download' not in sys.argv:
    if '--pretax' in sys.argv: OUT=Path('results/wider_pretax')
    main('--verify' in sys.argv)


