"""Rebuild cash after investment from first reported current-period YTD data."""
from market_source import *
from collections import defaultdict
from wider_healthcare import REV
import argparse
CF=['NetCashProvidedByUsedInOperatingActivities','NetCashProvidedByUsedInOperatingActivitiesContinuingOperations']
INV=['PaymentsToAcquirePropertyPlantAndEquipment','PaymentsToAcquireOtherPropertyPlantAndEquipment','PaymentsToAcquireProductiveAssets']
RT=REV+['SalesRevenueServicesNet','HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts','HealthCareOrganizationRevenueNetOfPatientServiceRevenueProvisions']
def parse(t):
    sector,cik=ALL[t]
    fs=json.load(gzip.open(secpath(t),'rt'))['facts']['us-gaap']
    values=defaultdict(lambda:defaultdict(list))
    for field,tags in [('ocf',CF),('spend',INV),('sales',['Revenues'] if sector=='managed_care' else RT)]:
        for rank,tag in enumerate(tags):
            for row in fs.get(tag,{}).get('units',{}).get('USD',[]):
                start,end,filed=row.get('start'),row['end'],row['filed']
                if row['form'] not in ['10-Q','10-K'] or not start or end<'2010' or filed>'2026-09-30':continue
                if not 0<(pd.Timestamp(filed)-pd.Timestamp(end)).days<=120:continue
                days=1+(pd.Timestamp(end)-pd.Timestamp(start)).days
                q=round(days/91.3125)
                if q not in [1,2,3,4] or abs(days-91.3125*q)>17 or (row['form']=='10-K')!=(q==4):continue
                key=(end,filed,row['accn'],start,q)
                values[key][field].append((rank,tag,row['val']))
    valid=[]
    for k,fields in values.items():
        if len(fields)<3:continue
        end,filed,acc,start,q=k
        r=dict(ticker=t,basket=sector,end=end,filed=filed,accession=acc,start=start,q=q)
        for field,items in fields.items():
            _,tag,value=min(items)
            if len({v for _,a,v in items if a==tag})>1:break
            r[field]=value;r[field+'_tag']=tag
        else:
            if r['sales']>0 and r['spend']>=0:valid.append(r)
    if not valid:return [],[]
    d=pd.DataFrame(valid).sort_values(['end','filed','q'],ascending=[True,True,False]).drop_duplicates('end').to_dict('records')
    quarterly=[];out=[]
    for i,r in enumerate(d):
        prior=d[i-1] if i else None
        if r['q']>1 and (prior is None or prior['q']!=r['q']-1 or prior['start']!=r['start'] or prior['filed']>=r['filed']):continue
        a={f:r[f]-(prior[f] if r['q']>1 else 0) for f in ['sales','ocf','spend']}
        if a['sales']<=0 or a['spend']<0:continue
        quarterly.append({**r,**a})
        w=quarterly[-8:]
        if len(w)<8 or any((b['q']-a['q'])%4!=1 or not 75<=(pd.Timestamp(b['end'])-pd.Timestamp(a['end'])).days<=108 for a,b in zip(w,w[1:])):continue
        if max(f['filed'] for f in w)!=r['filed']:continue
        s,c,k=np.array([[f[y] for f in w] for y in ['sales','ocf','spend']],float).reshape(3,2,4).sum(-1)
        margin=100*(c-k)/s
        out.append(dict(ticker=t,basket=sector,period=r['end'],filed=r['filed'],accession=r['accession'],chg=margin[1]-margin[0],level=margin[1],cash=100*(c[1]/s[1]-c[0]/s[0]),sales=100*(s[1]/s[0]-1),ocf=c[1],capex=k[1],revenue=s[1]))
    return d,out

def prices(t):
    r=json.load(gzip.open(quote(t),'rt'))['chart']['result'][0]
    idx=pd.to_datetime(r['timestamp'],unit='s',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    a=pd.DataFrame(dict(price=r['indicators']['adjclose'][0]['adjclose'],closing=r['indicators']['quote'][0]['close']),index=idx)
    assert a.index.is_unique and a.index.is_monotonic_increasing
    return a.loc[:'2026-09-30']
def main():
    facts=[];features=[]
    for t in ALL:
        d,z=parse(t);facts+=d;features+=z
    pd.DataFrame(facts).to_csv(O/'ytd_audit.csv',index=False)
    f=pd.DataFrame(features)
    f.to_csv(O/'features.csv',index=False)
    market=prices('SPY');calendar=market.index
    dates=calendar.to_series().groupby(calendar.to_period('Q')).max()
    dates=dates.loc['2014Q1':'2026Q3']
    assert len(dates)==51
    snap=[];missing=[];audit=[]
    for t,(sector,cik) in ALL.items():
        if t in ['SEM','TECH']:
            for ent in dates[:-1]:missing.append([t,ent.date(),'price series unavailable'])
            continue
        p=prices(t).reindex(calendar)
        jumps=p.price.pct_change(fill_method=None)
        audit.append([t,p.price.first_valid_index(),p.price.last_valid_index(),len(f[f.ticker==t]),jumps.abs().max(),jumps.abs().idxmax(),p.loc[p.price.first_valid_index():].price.isna().sum()])
        for ent,ext in zip(dates,dates[1:]):
            i=calendar.get_loc(ent);j=calendar.get_loc(ext)
            cut=calendar[i-5]
            available=f[(f.ticker==t)&(f.filed<=cut.strftime('%Y-%m-%d'))]
            reason=None
            if not len(available):reason='no eight-quarter signal'
            elif (ent-pd.Timestamp(available.period.iloc[-1])).days>180:reason='stale signal'
            elif pd.isna(p.price[ent]) or pd.isna(p.closing.iloc[i-1]):reason='no entry quote'
            elif pd.isna(p.price[ext]):raise ValueError(('exit missing',t,ent))
            if reason:
                missing.append([t,ent.date(),reason]);continue
            z=available.iloc[-1].to_dict()
            assert pd.Timestamp(z['filed'])<=cut
            snap.append(dict(**z,entry=str(ent.date()),exit=str(ext.date()),cut=str(cut.date()),above5=int(p.closing.iloc[i-1]>=5),
                    mom=p.price.iloc[i-21]/p.price.iloc[i-252]-1,ret=p.price[ext]/p.price[ent]-1,
                    delay=p.price.iloc[j]/p.price.iloc[i+5]-1,
                    vol=p.price.pct_change(fill_method=None).iloc[i-126:i].std()*np.sqrt(252)))
    pd.DataFrame(snap).to_csv(O/'snapshots.csv',index=False,float_format='%.12g')
    pd.DataFrame(audit,columns='ticker first last features max_daily_abs day missing'.split()).to_csv(O/'coverage.csv',index=False)
    pd.DataFrame(missing,columns='ticker date reason'.split()).to_csv(O/'exclusions.csv',index=False)
    benchmarks=[]
    for t in ['SPY','XLV']:
        p=prices(t).price
        for x,y in zip(dates,dates[1:]):benchmarks.append([t,x.date(),y.date(),p[y]/p[x]-1])
    pd.DataFrame(benchmarks,columns=['ticker','entry','exit','ret']).to_csv(O/'benchmark.csv',index=False)
    print(len(snap),'eligible before screen')
if __name__=='__main__':main()
