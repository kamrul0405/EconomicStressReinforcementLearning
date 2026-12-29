import pathlib, requests, concurrent.futures, hashlib, json, zipfile, io
p=pathlib.Path('data')
base="https://data.cms.gov/provider-data/sites/default/files/dataset-archives/theme/hospitals/"
dates=["2019-10-31","2020-10-16","2021-10-27","2022-10-06","2023-11-06","2024-10-30","2025-11-26"]
jobs={f"quality_{d[:4]}.zip":base+f"hospitals_{d}.zip" for d in dates}
jobs["linkage_2023.csv"]="https://www.ahrq.gov/sites/default/files/wysiwyg/chsp/compendium/chsp-hospital-linkage-2023.csv"
jobs["linkage_2020.csv"]="https://www.ahrq.gov/sites/default/files/wysiwyg/chsp/compendium/chsp-hospital-linkage-2020-rev.csv"
def get(it):
 k,u=it
 try:
    r=requests.get(u,timeout=120); print(k,r.status_code,len(r.content),r.content[:15],flush=True)
    if r.status_code!=200 or (k.endswith('.zip') and not r.content.startswith(b'PK')) or (k.endswith('.csv') and b'<html' in r.content[:500].lower()):return dict(file=k,url=u,error=f"unavailable/unexpected payload HTTP {r.status_code}")
    (p/k).write_bytes(r.content)
    if k.endswith('.zip'):
        z=zipfile.ZipFile(io.BytesIO(r.content));print(k,[x for x in z.namelist() if ('Unplanned' in x or 'Complications' in x or 'Mortality' in x or 'Readmissions' in x) and 'Hospital' in x][:12],flush=True)
    return dict(file=k,url=u,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest())
 except Exception as e:return dict(file=k,url=u,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:rows=list(ex.map(get,jobs.items()))
(p/"additional_manifest.json").write_text(json.dumps(rows,indent=2),encoding='utf-8')
