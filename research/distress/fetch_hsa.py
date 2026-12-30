"""Fetch pinned CMS Hospital Service Area aggregate files into local data/hsa."""
from pathlib import Path
import hashlib,json,requests,sys
from concurrent.futures import ThreadPoolExecutor
manifest=json.loads((Path(__file__).resolve().parent/'data/hsa_manifest.json').read_text(encoding='utf-8-sig'))
dest=Path(sys.argv[1] if len(sys.argv)>1 else 'data')/'hsa';dest.mkdir(exist_ok=True,parents=True)
def digest(f):
 h=hashlib.sha256()
 with f.open('rb') as i:
  for c in iter(lambda:i.read(1024*1024),b''):h.update(c)
 return h.hexdigest()
def fetch(a):
 f=dest/f"hsa_{a['year']}.csv"
 if not f.exists():
  with requests.get(a['url'],stream=True,timeout=(20,120)) as r:
   r.raise_for_status()
   with f.with_suffix('.tmp').open('wb') as out:
    for c in r.iter_content(1024*1024):out.write(c)
  f.with_suffix('.tmp').replace(f)
 assert f.stat().st_size==a['bytes'] and digest(f)==a['sha256'],f
 print(f.name,'verified',flush=True)
with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(fetch,manifest))
