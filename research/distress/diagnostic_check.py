"""Independent checks on the raw component counts of three pinned NHS files."""
import csv,io,zipfile,hashlib,requests
from collections import defaultdict
from diagnostic_policy import OUT,pd
d=pd.read_csv(OUT/'panel.csv')
for r in pd.read_csv(OUT/'sources.csv').iloc[[0,33,-1]].itertuples():
    assert r.url.startswith('https://www.england.nhs.uk/')
    raw=requests.get(r.url,timeout=60).content
    assert hashlib.sha256(raw).hexdigest()==r.sha256
    vals=defaultdict(lambda:[0,0])
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows=csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]),encoding='latin1'))
        for row in rows:
            key=(row['Provider Org Code'],row['Diagnostic Tests'])
            if key[0].startswith('R') and key[1] in ['CT','MRI']:
                vals[key][0]+=sum(int(float(row[k])) for k in row if 'Week' in k)
                vals[key][1]+=sum(int(float(row[k])) for k in ['Waiting List Activity','Unscheduled Activity','Planned Activity'])
    expected={(a.provider,a.test):[a.queue,a.activity] for a in d[d.month==r.month].itertuples()}
    assert vals==expected, (r.month,[(k,v,expected.get(k)) for k,v in vals.items() if v!=expected.get(k)][:4])
    print(r.month,len(vals),'matched from components')
