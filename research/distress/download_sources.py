import hashlib, json, requests, pathlib, concurrent.futures, re
from bs4 import BeautifulSoup
root=pathlib.Path("data");root.mkdir(exist_ok=True)
u="https://www.shepscenter.unc.edu/programs-projects/rural-health/rural-hospital-closures/"
r=requests.get(u,timeout=45);r.raise_for_status()
s=BeautifulSoup(r.content,"html.parser")
url=next(a["href"] for a in s.find_all("a",href=True) if "/download/11619/" in a["href"])
cat=requests.get("https://data.cms.gov/data.json",timeout=60);cat.raise_for_status()
jobs={}
for d in cat.json()["dataset"]:
    if d.get("title","").startswith("Hospital Provider Cost Report :"):
        year=int(d["title"].split(":")[1].strip()[:4])
        if 2011<=year<=2024:
            jobs[f"cost_{year}.csv"]=next(a["downloadURL"] for a in d["distribution"] if a.get("downloadURL","").endswith(".csv"))
jobs["closures_download"]=url
jobs["closures_page.html"]=u
def get(kv):
    name, url=kv; fp=root/name
    if not fp.exists():
        r=requests.get(url,timeout=120);r.raise_for_status()
        fp.write_bytes(r.content)
    data=fp.read_bytes()
    print(name,len(data),data[:12],flush=True)
    return dict(file=name,url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p: rows=list(p.map(get,jobs.items()))
(root/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
print("Done.",flush=True)
