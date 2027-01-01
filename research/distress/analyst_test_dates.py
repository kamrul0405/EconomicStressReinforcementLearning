"""Optional collection: save only relevant filing metadata from public SEC submissions.
Prefer the shipped snapshot when replaying; live submissions roll forward.
"""
from pathlib import Path
import hashlib
import time
import pandas as pd
import requests

def fetch(dest):
    manifest = pd.read_csv(Path(__file__).parent/'results/filing_forecast/source_manifest.csv')
    events = []
    for firm in manifest.itertuples():
        url = f'https://data.sec.gov/submissions/CIK{firm.cik:010d}.json'
        res = requests.get(url, headers={'User-Agent':'Academic noncommercial research'}, timeout=30)
        res.raise_for_status()
        entry = res.json()
        assert int(entry['cik']) == firm.cik
        filings = pd.DataFrame(entry['filings']['recent'])
        digest = hashlib.sha256(res.content).hexdigest()
        assert filings.filingDate.min() <= '2022-03-31'
        x = filings[(filings.form.isin(['10-K','10-Q']) |
                     ((filings.form=='8-K') & filings['items'].str.contains(r'\b2\.02\b'))) &
                    filings.filingDate.between('2022-01-01','2026-12-30')].copy()
        x = x[['form','filingDate','reportDate','accessionNumber','items','acceptanceDateTime']]
        x['ticker'] = firm.ticker
        x['source'] = url
        x['source_sha256'] = digest
        x['url'] = [f'https://www.sec.gov/Archives/edgar/data/{firm.cik}/{a.replace("-", "")}/{a}-index.htm' for a in x.accessionNumber]
        print(firm.ticker, filings.filingDate.min(), filings.filingDate.max(),x.filingDate.max(), len(x))
        events.append(x)
        time.sleep(.5)
    dest.mkdir(exist_ok=True,parents=True)
    pd.concat(events,ignore_index=True).to_csv(dest/'event_dates.csv',index=False)

if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path,help='New directory for checking updates; do not overwrite the historical snapshot')
    fetch(p.parse_args().output)

