"""Public SEC filings, daily adjusted equity histories and quarterly summaries for local research."""
from pathlib import Path
import json,gzip,hashlib,requests,time,datetime
import pandas as pd,numpy as np
from wider_healthcare import UNIVERSE,DATA
O=Path('results/market')
MORE={'hospitals':dict(HCA=860730,UHS=352915,THC=70318,CYH=1108109),
 'rep_biotech':dict(AMGN=318154,BIIB=875045,REGN=872589,VRTX=875320),
 'rep_devices':dict(ALGN=1097149,EW=1099800,PODD=1145197,DXCM=1093557),
 'rep_care':dict(CHE=19584,ENSG=1125376,SEM=1320414,SGRY=1638833)}
ALL={**UNIVERSE,**{t:(s,c) for s,v in MORE.items() for t,c in v.items()}}
CACHE=Path('data/market_cache')
def secpath(t):return DATA/f'{t}.json.gz' if t in UNIVERSE else CACHE/f'{t}.json.gz'
def quote(t):return CACHE/f'{t}_daily.json.gz'
def save(file,url):
    if not file.exists():
        for retry in range(3):
            try:
                r=requests.get(url,headers={'User-Agent':'Mozilla/5.0 (compatible; personal academic analysis)' if 'yahoo' in url else 'Academic noncommercial research'},timeout=20)
                r.raise_for_status();json.loads(r.content)
                file.write_bytes(gzip.compress(r.content,mtime=0))
                time.sleep(.45);break
            except Exception as e:
                print(file,type(e).__name__,str(e)[:70],flush=True)
                if retry==2:raise
                time.sleep(3+retry)
    raw=gzip.decompress(file.read_bytes())
    return json.loads(raw),hashlib.sha256(raw).hexdigest()
def fetch():
    CACHE.mkdir(exist_ok=True,parents=True);O.mkdir(exist_ok=True,parents=True)
    rows=[]
    for t in [*ALL,'XLV','SPY']:
        if t in ALL:
            s,c=ALL[t]
            url=f'https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010}.json'
            j,key=save(secpath(t),url)
            assert int(j['cik'])==c
            rows.append([t,'SEC',j['entityName'],key,url])
            print(t,j['entityName'],flush=True)
        url=f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1=1325376000&period2=1793491200&interval=1d&events=div%2Csplits'
        if t=='SEM':
            rows.append([t,'unavailable','No comparable price series after acquisition','',url])
            continue
        j,key=save(quote(t),url)
        h=j['chart']['result'][0]['meta']
        assert h['currency']=='USD' and h['symbol']==t
        rows.append([t,'Yahoo',h.get('longName',h.get('shortName')),key,url])
    pd.DataFrame(rows,columns='ticker source name sha256 url'.split()).to_csv(O/'sources.csv',index=False)
if __name__=='__main__':fetch()
