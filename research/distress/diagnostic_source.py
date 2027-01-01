"""Build derived provider series from NHS England DM01 (not the CDC subset)."""
import calendar,hashlib,io,zipfile,re
from pathlib import Path
import pandas as pd
import requests,bs4
from concurrent.futures import ThreadPoolExecutor
BASE='https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/'
OUT=Path('results/diagnostics')
def get(url):
    assert url.startswith('https://www.england.nhs.uk/')
    r=requests.get(url,timeout=45)
    r.raise_for_status()
    return r.content
def one(url):
    raw=get(url)
    key=hashlib.sha256(raw).hexdigest()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.lower().endswith('.csv')]
        assert len(names)==1 and z.getinfo(names[0]).file_size<100000000
        d=pd.read_csv(z.open(names[0]),encoding='latin1',dtype=str,keep_default_na=False)
    d.columns=d.columns.str.strip()
    assert d.Period.nunique()==1
    date=re.search(r'([A-Za-z]+)[ -](20\d\d)',d.Period.iloc[0])
    month=pd.to_datetime(' '.join(date.groups()),format='%B %Y').strftime('%Y-%m')
    code='Provider Org Code'
    mode='Diagnostic Tests'
    cols=['Total WL','Total Activity']
    x=d[d[code].str.startswith('R') & d[mode].isin(['MRI','CT'])].copy()
    assert x[mode].nunique()==2,(month,d[mode].unique())
    for k in cols:
        x[k]=pd.to_numeric(x[k].str.replace(',','',regex=False),errors='coerce')
        assert (x[k].dropna()>=0).all()
    x=x.drop(index=x.index[x.groupby([code,mode])[cols].transform('count').min(axis=1)<x.groupby([code,mode])[mode].transform('size')])
    panel=x.groupby([code,mode],as_index=False)[cols].sum()
    panel.columns=['provider','test','queue','activity']
    panel.insert(0,'month',month)
    print(month,len(panel),flush=True)
    return [month,url,key,len(d),len(panel)],panel

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    files=[]
    for y in range(21,27):
        page=BASE+'monthly-diagnostics-data-20%d-%d/'%(y,y+1)
        soup=bs4.BeautifulSoup(get(page),'html.parser')
        files.extend(dict.fromkeys(a['href'] for a in soup.select('a[href]') if a['href'].lower().endswith('.zip') and 'cdc' not in a['href'].lower()))
    assert len(files)==67
    with ThreadPoolExecutor(3) as pool:
        items=list(pool.map(one,files))
    man=pd.DataFrame([r for r,p in items],columns=['month','url','sha256','source_rows','aggregates']).sort_values('month')
    assert man.month.tolist()==pd.period_range('2021-04','2026-10',freq='M').astype(str).tolist()
    panel=pd.concat([p for r,p in items]).sort_values(['month','provider','test'])
    assert not panel.duplicated(['month','provider','test']).any()
    man.to_csv(OUT/'sources.csv',index=False)
    panel.to_csv(OUT/'panel.csv',index=False)
if __name__=='__main__': main()
