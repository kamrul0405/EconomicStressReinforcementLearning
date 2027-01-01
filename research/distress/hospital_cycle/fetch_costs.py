"""Optional download of exactly the 14 manifest-pinned CMS cost files."""
from pathlib import Path
import argparse
import hashlib
import json
from urllib.request import urlopen

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    raw = parser.parse_args().raw
    raw.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).resolve().parents[1] / 'data/manifest.json'
    files = {r['file']: r for r in json.loads(manifest.read_text())}
    for year in range(2011, 2025):
        path = raw / f'cost_{year}.csv'
        item = files[path.name]
        if not item['url'].startswith('https://data.cms.gov/'):
            raise ValueError('Unexpected source')
        exists = path.exists()
        if exists:
            buf = path.read_bytes()
        else:
            with urlopen(item['url'], timeout=120) as response:
                buf = response.read(item['bytes'] + 1)
        if hashlib.sha256(buf).hexdigest() != item['sha256']:
            raise ValueError(f'Unexpected {year} vintage; obtain the archived file')
        if not exists:
            with path.open('xb') as f:
                f.write(buf)
        print(year, 'verified')
