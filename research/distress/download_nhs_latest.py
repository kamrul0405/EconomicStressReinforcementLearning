import requests,re,json,hashlib
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from pathlib import Path
import concurrent.futures,pandas as pd
u='https://www.england.nhs.uk/statistics/statistical-work-areas/bed-availability-and-occupancy/bed-data-overnight/'
r=requests.get(u,timeout=30);r.raise_for_status()
jobs={}
for a in BeautifulSoup(r.content,'html.parser').find_all('a',href=True):
 t=a.get_text(" ",strip=True);x=a['href'];g=re.search(r'Quarter ([1-4]), (202[456])-\d\d',t)
 if g and x.endswith('.xlsx'):
    q,y=map(int,g.groups())
    if y>=2025 or (y==2024 and q>=2):jobs[f'nhs_{y}_q{q}.xlsx']=urljoin(u,x)
p=Path('data')
def fetch(j):
 k,u=j;r=requests.get(u,timeout=45);r.raise_for_status();f=p/k;f.write_bytes(r.content);print(k,len(r.content),flush=True)
 return dict(file=k,url=u,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest())
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:rows=list(e.map(fetch,jobs.items()))
(p/'nhs_xlsx_manifest.json').write_text(json.dumps(rows,indent=2))
for key in [next(iter(jobs)),'nhs_2024_q2.xlsx']:
 x=pd.ExcelFile(p/key);print(key,x.sheet_names)
 for name in x.sheet_names:
    d=pd.read_excel(x,name,header=None,nrows=12)
    print(name,d.shape,d.iloc[:10,:12].to_string(index=False,header=False)[:1800])
