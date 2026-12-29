"""Nominal-forecast receding-horizon planning on a fresh matched path bank."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linprog

from . import decision_audit as audit, forward_eval
from .stress import BASE, METRICS, SEEDS, shock_bank, simulate, write_csv

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT/"configs/mpc.json").read_text())
OUT = ROOT/"results/mpc"
PATHS = np.arange(SPEC["path_start"], SPEC["path_start"]+SPEC["path_count"])
METHODS = audit.METHODS + ["h1_coverage","h1_minimum","h4_coverage","h4_minimum"]
CASES = audit.CASES


def allocation(capacity, demand, prices, budget, weight, depreciation, discount):
    """LP in time-indexed spends, served, minimum access and spend floor.

    Capacity after t purchases is depreciated initial stock plus the sum
    of each depreciated purchase. Never uses realised future shocks.
    """
    cap, d, p = map(lambda z: np.asarray(z,dtype=float), (capacity,demand,prices))
    if d.ndim != 2 or d.shape != p.shape or cap.shape != d.shape[1:]:
        raise ValueError("Expected aligned H by region forecasts")
    h,n = d.shape
    if h < 1 or n < 2 or not np.isfinite(np.r_[cap,d.ravel(),p.ravel(),budget,weight,depreciation,discount]).all() or (
        (cap<0).any() or (d<=0).any() or (p<=0).any() or budget<=0 or weight<0
        or not 0<=depreciation<1 or not 0<discount<=1):
        raise ValueError("Invalid planning input")
    width=2*n+2
    A=np.zeros((4*n*h,width*h))
    b=np.zeros(4*n*h)
    eq=np.zeros((h,width*h))
    objective=np.zeros(width*h)
    bounds=[]
    R=np.exp(4.)
    decay=1-depreciation
    for t in range(h):
        o=t*width
        eq[t,o:o+n]=1
        objective[o+n:o+2*n]=-discount**t/d[t].sum()
        objective[o+2*n]=-weight*discount**t
        bounds.extend([(0,None)]*n+[(0,di) for di in d[t]]+[(0,1),(0,None)])
        for i in range(n):
            row=(t*4*n)+i
            # served(t) <= stock(t+1) after this quarter's investment.
            for k in range(t+1):
                A[row,k*width+i]=-decay**(t-k)/p[k,i]
            A[row,o+n+i]=1
            b[row]=cap[i]*decay**(t+1)
            A[row+n,o+n+i]=-1
            A[row+n,o+2*n]=d[t,i]
            A[row+2*n,o+i]=-1
            A[row+2*n,o+2*n+1]=1
            A[row+3*n,o+i]=1
            A[row+3*n,o+2*n+1]=-R
    sol=linprog(objective,A_ub=A,b_ub=b,A_eq=eq,b_eq=np.full(h,budget),
                bounds=bounds,method="highs")
    if not sol.success: raise RuntimeError(sol.message)
    spend=sol.x.reshape(h,width)[:,:n]
    if np.any(spend<=0) or np.any(spend.max(1)/spend.min(1)>R*(1+1e-7)):
        raise RuntimeError("Infeasible investment")
    np.testing.assert_allclose(spend.sum(1),budget,atol=1e-7)
    return spend


def actor(cfg,steps,weight):
    def act(obs):
        cap,_,price=np.split(np.asarray(obs)[:,:-1],3,axis=1)
        q=int(round(float(obs[0,-1])*cfg["horizon"]))
        h=min(steps,cfg["horizon"]-q)
        demand=np.array(BASE["demand"])[None,:]*(1+BASE["growth"])**np.arange(q+1,q+h+1)[:,None]
        actions=[]
        for c,p in zip(cap,price):
            prices=np.tile(BASE["unit_price"],(h,1))
            prices[0]=p
            spend=allocation(c,demand,prices,cfg["budget"],weight,
                             cfg["depreciation"],SPEC["discount"])[0]
            actions.append(np.clip(1+.5*np.log(spend/spend.max()),-1,1))
        return np.stack(actions)
    return act


def labels():
    return dict(scenarios=np.array(CASES),methods=np.array(METHODS),
                seeds=np.array(SEEDS),paths=PATHS,metrics=np.array(METRICS))


def run():
    models=forward_eval.actors()
    v=np.empty((len(CASES),len(METHODS),len(SEEDS),len(PATHS),len(METRICS)))
    for i,case in enumerate(audit.SPEC["scenarios"]):
        cfg=dict(BASE,**case["overrides"])
        shocks=shock_bank(PATHS,cfg)
        for j,group in enumerate(models):
            for k,policy in enumerate(group):
                v[i,j,k]=simulate(cfg,shocks,policy)
        controls=[forward_eval.priority,audit.actor(cfg,0),audit.actor(cfg,.25)]
        controls += [actor(cfg,h,w) for h in SPEC["horizons"] for w in SPEC["weights"]]
        for j,policy in enumerate(controls,4):
            v[i,j]=simulate(cfg,shocks,policy)[None]
            print(case["name"],METHODS[j],"done",flush=True)
    return v


def tables(v,dest):
    shape=(len(CASES),len(METHODS),len(SEEDS),len(PATHS),len(METRICS))
    if v.shape!=shape or not np.isfinite(v).all():
        raise ValueError("Invalid outcome cube")
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SPEC["bootstrap_seed"])
    rows=[]; deltas=[]
    for i,case in enumerate(CASES):
        for j,method in enumerate(METHODS):
            for k,metric in enumerate(METRICS):
                if j>=4:
                    np.testing.assert_array_equal(v[i,j],np.broadcast_to(v[i,j,0],v[i,j].shape))
                avg=v[i,j,:,:,k].mean()
                rows.append([case,method,metric,avg])
        pairs=[(9,7),(10,8),(7,5),(8,6),(0,9),(3,10),(10,4),(9,4)]
        for a,b in pairs:
            x=v[i,a]-v[i,b]
            if a>=4 and b>=4: x=x[:1]
            boot=audit.sample_shock_seed_means(x,SPEC["bootstrap_draws"],rng)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                deltas.append([case,METHODS[a],METHODS[b],metric,x[:,:,k].mean(),lo[k],hi[k]])
    write_csv(dest/"summary.csv",["scenario","method","metric","mean"],rows)
    write_csv(dest/"contrasts.csv",["scenario","method","reference","metric","mean","boot_lo","boot_hi"],deltas)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--traces",action="store_true")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.traces:
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            for k,val in labels().items(): np.testing.assert_array_equal(z[k],val)
            v=z["outcomes"]
    else: v=run()
    if args.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as tmp:
            tables(v,Path(tmp))
            for name in ("summary.csv","contrasts.csv"):
                check_table(Path(tmp)/name,OUT/name)
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            np.testing.assert_allclose(v,z["outcomes"],atol=2e-5,rtol=2e-6)
        print("MPC evidence verified")
    else:
        tables(v,OUT)
        if not args.traces: np.savez_compressed(OUT/"outcomes.npz",outcomes=v,**labels())


if __name__=="__main__":
    main()

