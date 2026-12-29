"""Frozen-policy Australian activity-transfer audit, using approximate chart data."""
import argparse,csv,json,tempfile
from pathlib import Path
import numpy as np
from . import finance as f, forward_eval as fw, decision_audit as audit
from .stress import BASE, shock_bank, write_csv
ROOT=f.ROOT
SPEC=json.loads((ROOT/"configs/australia.json").read_text())
OUT=ROOT/"results/australia"
PATHS=np.arange(SPEC["path_start"],SPEC["path_start"]+SPEC["path_count"])
METHODS=f.METHODS
METRICS=f.METRICS

def profile():
    with (ROOT/"data/aihw_imaging_chart.csv").open() as fp:rows=list(csv.DictReader(fp))
    years=[r["financial_year"] for r in rows]
    assert years==[f"{i}-{str(i+1)[-2:]}" for i in range(2014,2025)]
    raw=np.array([[float(r[m]) for m in ("MRI","CT","Ultrasound","Radiography","Nuclear")] for r in rows])
    assert abs(raw[0].sum()-23.9)<.21 and abs(raw[-1].sum()-32.2)<.21
    a=np.column_stack((raw[:,:3],raw[:,3:].sum(1)))[years.index(SPEC["base_year"]):]
    n=SPEC["horizon"];assert len(a)==n//4+1
    interp=np.exp(np.stack([np.interp(np.arange(n+1),np.arange(len(a))*4,np.log(a[:,i])) for i in range(4)],axis=1))
    np.testing.assert_allclose(interp[::4],a,rtol=1e-12)
    base=400*a[0]/a[0].sum()
    cfg=dict(BASE,demand=base.tolist(),capacity=(base*np.array(f.SPEC["capacity_ratios"])).tolist(),unit_price=f.SPEC["unit_price"],horizon=n)
    return cfg,interp/a[0],raw

def inputs(i,cfg,indices):
    case=SPEC["cases"][i]
    c=dict(cfg,unit_price=(np.array(cfg["unit_price"])*case["price_multiplier"]).tolist())
    b=shock_bank(PATHS,c)
    d=np.array(c["demand"])[None,None,:]*indices[None,:,:]*np.exp(c["demand_sd"]*b[:,:,0,:])
    p=np.array(c["unit_price"])[None,None,:]*np.exp(c["price_sd"]*b[:,:,1,:])
    w=np.ones(4) if case["weighting"]=="equal" else f.profile()[1].copy()
    vol=np.array(c["demand"])/400
    w/=w@vol
    return c,d,p,w,SPEC["margin"]*case["margin_multiplier"]

def collect(par):
    cfg,idx,_=profile();old=fw.actors()
    v=np.empty((len(SPEC["cases"]),len(METHODS),5,len(PATHS),len(METRICS)))
    for i,case in enumerate(SPEC["cases"]):
        c,d,p,w,m=inputs(i,cfg,idx)
        groups=[old[0],old[3],[fw.priority]*5,[lambda obs:np.zeros((len(obs),4))]*5,[f.plan(c,w,m)]*5,[f.policy(pv,w) for pv in par[0]],[f.policy(pv,w) for pv in par[1]]]
        for j,group in enumerate(groups):
            for k,actor in enumerate(group):
                if j in (2,3,4) and k>0:v[i,j,k]=v[i,j,0];continue
                v[i,j,k],_=f.path_metrics(c,d,p,actor,w,m)
            print(case["name"],METHODS[j],flush=True)
    return v

def tables(v,dest):
    assert np.isfinite(v).all()
    rng=np.random.default_rng(SPEC["bootstrap_seed"]);summary=[];contrasts=[]
    npvid=METRICS.index("npv")
    for i,case in enumerate(SPEC["cases"]):
        for j,method in enumerate(METHODS):
            for k,metric in enumerate(METRICS):
                summary.append([case["name"],method,metric,v[i,j,:,:,k].mean()])
            x=v[i,j,:,:,npvid].ravel()
            summary.extend([[case["name"],method,"negative_npv_pct",100*np.mean(x<0)],
                            [case["name"],method,"npv_p10",np.quantile(x,.1)],
                            [case["name"],method,"npv_p90",np.quantile(x,.9)]])
        for a,b in [(5,0),(5,4),(5,2),(6,5),(6,2)]:
            x=v[i,a]-v[i,b]
            boot=audit.sample_shock_seed_means(x,SPEC["bootstrap_draws"],rng)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                contrasts.append([case["name"],METHODS[a],METHODS[b],metric,x[:,:,k].mean(),lo[k],hi[k]])
    dest.mkdir(parents=True,exist_ok=True)
    write_csv(dest/"summary.csv",["case","method","metric","mean"],summary)
    write_csv(dest/"contrasts.csv",["case","method","reference","metric","mean","boot_lo","boot_hi"],contrasts)

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");args=p.parse_args()
    par,_=f.fits();cfg,idx,raw=profile()
    if args.verify:
        from scripts.verify import check_table
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            v=z["outcomes"];np.testing.assert_array_equal(z["raw"],raw);np.testing.assert_array_equal(z["paths"],PATHS)
        for i in range(len(SPEC["cases"])):
            c,d,p,w,m=inputs(i,cfg,idx)
            for j in range(2):
                for k in range(5):
                    r,_=f.path_metrics(c,d,p,f.policy(par[j,k],w),w,m)
                    np.testing.assert_allclose(r,v[i,5+j,k],rtol=2e-6,atol=3e-5)
            for j,a in [(2,fw.priority),(3,lambda obs:np.zeros((len(obs),4)))]:
                r,_=f.path_metrics(c,d,p,a,w,m)
                np.testing.assert_allclose(r,v[i,j,0],rtol=2e-6,atol=3e-5)
        with tempfile.TemporaryDirectory() as d:
            tables(v,Path(d))
            for name in ["summary.csv","contrasts.csv"]:check_table(Path(d)/name,OUT/name)
        print("Australian transfer evidence verified");return
    if (OUT/"outcomes.npz").exists():raise FileExistsError("Preserve previous outcomes")
    v=collect(par);tables(v,OUT);np.savez_compressed(OUT/"outcomes.npz",outcomes=v,raw=raw,paths=PATHS)
    print("Australian transfer complete",flush=True)
if __name__=="__main__":main()
