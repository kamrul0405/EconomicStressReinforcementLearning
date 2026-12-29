import requests, pathlib, json, hashlib, pandas as pd
p=pathlib.Path('data');r=requests.get('https://data.cms.gov/data.json',timeout=60);r.raise_for_status()
ds=[d for d in r.json().get('dataset',[]) if d.get('title','').startswith('Hospital Change of Ownership :')]
print([(d['title'],[x.get('downloadURL') for x in d['distribution'] if x.get('downloadURL')]) for d in ds[:4]],'count',len(ds),flush=True)
if ds:
    d=sorted(ds,key=lambda d:d['title'])[-1];urls=[x['downloadURL'] for x in d['distribution'] if x.get('downloadURL')]
    if urls:
        rr=requests.get(urls[0],timeout=60);rr.raise_for_status()
        (p/'hospital_chow.csv').write_bytes(rr.content)
        (p/'chow_manifest.json').write_text(json.dumps(dict(name=d['title'],url=urls[0],bytes=len(rr.content),sha256=hashlib.sha256(rr.content).hexdigest()),indent=2))
        x=pd.read_csv(p/'hospital_chow.csv',dtype=str,encoding='latin1')
        print('CHOW',len(x),list(x.columns),flush=True)

