import concurrent.futures,hashlib,json,pathlib,requests
p=pathlib.Path('data')
rows=json.loads((p/'manifest.json').read_text())+json.loads((p/'additional_manifest.json').read_text())
rows+=json.loads((p/'nhs_manifest.json').read_text())+json.loads((p/'nhs_xlsx_manifest.json').read_text())
rows=[r for r in rows if 'sha256' in r and r['file']!='closures_page.html']
def fetch(r):
 f=p/r['file']
 if not f.exists():
    a=requests.get(r['url'],timeout=150);a.raise_for_status();f.write_bytes(a.content)
 actual=hashlib.sha256(f.read_bytes()).hexdigest()
 if actual!=r['sha256']:raise ValueError(f"{f}: checksum changed; obtain archived vintage from source before reproducing")
 print(f,"verified")
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:list(e.map(fetch,rows))

