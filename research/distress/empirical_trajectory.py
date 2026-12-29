"""Event-time descriptive comparisons; resample closures, not individual hospitals."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/'results'
p=pd.read_csv(R/'panel_clean.csv',dtype={'ccn':str})
p['ccn']=p.ccn.str.zfill(6)
p=p.set_index(['ccn','year'])
pairs=pd.read_csv(R/'matched_pairs.csv',dtype={'treated':str,'control':str})
rows=[]
for x in pairs.itertuples():
    a,b=x.treated.zfill(6),x.control.zfill(6)
    for rel in range(-2,3):
        keys=[(a,x.year+rel),(b,x.year+rel),(a,x.year-1),(b,x.year-1)]
        if not all(k in p.index for k in keys): continue
        t,c,t0,c0=[p.loc[k] for k in keys]
        rows.append(dict(event=x.event_id,relative_year=rel,margin=100*((t.margin-t0.margin)-(c.margin-c0.margin)),
            discharges=100*np.log((t.discharges/t0.discharges)/(c.discharges/c0.discharges))))
d=pd.DataFrame(rows)
rng=np.random.default_rng(2027)
out=[]
for rel,g in d.groupby('relative_year'):
    for metric in ['margin','discharges']:
        v=g.groupby('event')[metric].mean().to_numpy()
        boot=rng.choice(v,(5000,len(v)),replace=True).mean(1)
        out.append(dict(relative_year=rel,metric=metric,pairs=len(g),events=len(v),mean=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
pd.DataFrame(out).to_csv(R/'event_trajectory.csv',index=False)
print(pd.DataFrame(out).to_string(index=False))
