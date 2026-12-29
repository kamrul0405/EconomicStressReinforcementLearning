import requests,hashlib,json,pandas as pd
from pathlib import Path
p=Path('data');base='https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2024/09/KH03-'
rows=[]
for name,tag in [('nhs_available.csv','Available'),('nhs_occupied.csv','Occupied')]:
 u=base+tag+'-Overnight-only.csv';r=requests.get(u,timeout=45);r.raise_for_status();(p/name).write_bytes(r.content);rows.append(dict(file=name,url=u,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest()))
 print(name,len(r.content),r.content[:550],flush=True)
(p/'nhs_manifest.json').write_text(json.dumps(rows,indent=2))
