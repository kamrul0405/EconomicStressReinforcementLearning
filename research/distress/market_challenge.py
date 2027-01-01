import market_panel as p
from market_source import *
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
O=Path('results/market_challenge')
NEW={'tools':dict(TMO=97745,DHR=313616,WAT=1000697,TECH=842023,A=1090872,MTD=1037646),
'equipment':dict(BAX=10456,TFX=96943,RMD=943819,WST=105770,COO=711404,MMSI=856982),
'services':dict(ACHC=1520697,USPH=885978,HCSG=731012,OPCH=1014739,MEDP=1668397,LNTH=1521036)}
ADD={t:(s,c) for s,v in NEW.items() for t,c in v.items()}
def one(t):
    s,c=ADD[t];u=f'https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010}.json'
    j,kh=save(secpath(t),u)
    assert int(j['cik'])==c
    q=f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1=1325376000&period2=1793491200&interval=1d&events=div%2Csplits'
    a,ph=save(quote(t),q)
    h=a['chart']['result'][0]['meta']
    assert h['currency']=='USD' and h['symbol']==t
    print(t,j['entityName'],h.get('longName'),flush=True)
    return [t,c,j['entityName'],h.get('longName'),kh,ph,u,q]
if __name__=='__main__':
    O.mkdir(exist_ok=True,parents=True)
    url='https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=2013-10-01&coed=2026-09-30'
    r=requests.get(url,timeout=30);r.raise_for_status()
    rates=pd.read_csv(BytesIO(r.content),parse_dates=['observation_date']).dropna()
    d=pd.read_csv('results/market/snapshots.csv',parse_dates=['cut'])[['cut']].drop_duplicates().sort_values('cut')
    z=pd.merge_asof(d,rates,left_on='cut',right_on='observation_date',direction='backward')
    assert (z.cut-z.observation_date).dt.days.max()<=7
    z.to_csv(O/'rates.csv',index=False)
    with ThreadPoolExecutor(3) as workers: rows=list(workers.map(one,ADD))
    pd.DataFrame(rows,columns='ticker cik company security sec_hash quote_hash sec_url price_url'.split()).to_csv(O/'sources.csv',index=False)
    p.ALL=ADD;p.O=O;p.main()
