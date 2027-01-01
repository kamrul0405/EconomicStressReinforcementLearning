"""Independent high-budget matched pair plus noise-aware PPO (separate process)."""
from pathlib import Path
import numpy as np
import route_signal as rs, route_noise as rn, closure_ppo_gpu as p
OUT=Path("results/severity")
SEED=126
if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for label in ("hidden","clean","aware"):
        tab=rs.train_config(label!="hidden",5)
        if label=="aware":
            tabs,_,_=rn.conditional_tables()
            tab=tuple(np.concatenate([t[k] for t in tabs]) if k<4 else tabs[0][k] for k in range(5))
            rs.m.cash,rs.m.serv,rs.m.profitA,rs.m.profitB,rs.m.COST=tab
            rs.m.tables=lambda *a,**kw:tab
        dev=p.Device()
        print(dev.dev.name,label,p.nactive*p.UPDATES,flush=True)
        z,v,pol,h=p.train(SEED,False,dev)
        np.savez_compressed(OUT/f"{label}_{SEED}.npz",policy=pol,history=np.array(h))
        print(label,h[-1],flush=True)
