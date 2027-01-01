"""Extend the existing reconciled DM01 panel with reported parent and 6+ week counts."""
import hashlib,zipfile,io,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from diagnostic_source import get,OUT
O=OUT.parent/'scarcity'
def one(r):
    for i in range(3):
        try:
            data=get(r.url)
            break
        except Exception:
            if i==2:raise
            time.sleep(3)
    assert hashlib.sha256(data).hexdigest()==r.sha256,r.month
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        f=next(n for n in z.namelist() if n.endswith('.csv'))
        d=pd.read_csv(z.open(f),encoding='latin1',keep_default_na=False,dtype=str)
    d.columns=d.columns.str.strip()
    k=['Provider Org Code','Diagnostic Tests']
    parent='Provider Parent Org Code'
    x=d[d[k[0]].str.startswith('R') & d[k[1]].isin(['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','DEXA_SCAN','FLEXI_SIGMOIDOSCOPY'])].copy()
    weeks=[a for a in d if 'Week' in a]
    assert len(weeks)==14 and weeks[6].startswith('06') and weeks[-1].startswith('13'),weeks
    for field in weeks+['Total WL','Total Activity']:
        x[field]=pd.to_numeric(x[field].str.replace(',','',regex=False))
    assert (x[weeks].sum(axis=1)==x['Total WL']).all()
    assert x.groupby(k)[parent].nunique().max()==1
    x['late']=x[weeks[6:]].sum(axis=1)
    a=x.groupby([*k,parent],as_index=False)[['Total WL','Total Activity','late']].sum()
    a.columns=['provider','test','parent','queue','activity','late']
    a['month']=r.month
    print(r.month,a.parent.nunique(),flush=True)
    return a
if __name__=='__main__':
    sources=pd.read_csv(OUT/'sources.csv').query("month>='2022-07'")
    with ThreadPoolExecutor(4) as p:
        x=pd.concat(p.map(one,sources.itertuples())).reset_index(drop=True)
    d=pd.read_csv(OUT/'panel.csv').query("month>='2022-07'")
    assert len(x.merge(d,validate='1:1'))==len(d)
    O.mkdir(exist_ok=True)
    original=pd.read_csv(O/'modalities.csv',keep_default_na=False)
    assert len(x.merge(original,validate="1:1"))==len(original)
    x[x.test.isin(['DEXA_SCAN','FLEXI_SIGMOIDOSCOPY'])].to_csv(O/'contracts_extra.csv',index=False)
