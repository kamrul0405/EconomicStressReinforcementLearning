"""GPU-accelerated CEM policy search; independent of the CleanRL trainer."""
import argparse
import csv
import json
import time
from pathlib import Path
import tempfile

import numpy as np
from . import decision_audit as audit, forward_eval
from .stress import BASE, METRICS, SEEDS, THRESHOLD, paths, shock_bank, simulate, write_csv

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/gpu_search.json").read_text())
OUT=ROOT/"results/gpu_search"
METHODS=forward_eval.METHODS+["priority","cem_coverage","cem_minimum"]
CASES=audit.CASES
PATHS=np.arange(SPEC["eval_start"],SPEC["eval_start"]+SPEC["eval_count"])
KERNEL=r"""
__kernel void evaluate(__global const float *theta,
                       __global const float *demand,
                       __global const float *price,
                       __global const float *initial,
                       const int npath, const int horizon,
                       const float budget, const float depreciation,
                       const float threshold,
                       __global float *out) {
    int gid=get_global_id(0), model=gid/npath, path=gid%npath;
    float c[4], share[4], value[5]={0,0,0,0,0};
    for(int i=0;i<4;i++) c[i]=initial[i];
    for(int t=0;t<horizon;t++){
        int off=4*(path*(horizon+1)+t);
        float md=0,mp=0,z=0;
        for(int i=0;i<4;i++){ md+=log(demand[off+i]); mp+=log(price[off+i]); }
        md*=.25f; mp*=.25f;
        for(int i=0;i<4;i++){
            float deficit=1.f-c[i]/demand[off+i];
            float lp=log(price[off+i])-mp;
            float ld=log(demand[off+i])-md;
            float pos=fmax(deficit,0.f);
            int k=model*5;
            float action=tanh(theta[k]*deficit+theta[k+1]*lp+theta[k+2]*ld+
                              theta[k+3]*deficit*lp+theta[k+4]*pos*pos);
            share[i]=exp(2.f*action); z+=share[i];
        }
        float served=0, total=0, lo=1.f, hi=0.f;
        for(int i=0;i<4;i++){
            c[i]=c[i]*(1.f-depreciation)+budget*share[i]/(z*price[off+i]);
            float d=demand[off+4+i], y=fmin(c[i],d), a=y/d;
            served+=y; total+=d; lo=fmin(lo,a); hi=fmax(hi,a);
        }
        value[0]+=100.f*served/total;
        value[1]+=100.f*(hi-lo);
        value[2]+=100.f*lo;
        value[3]+=served;
        value[4]+=100.f*(lo<threshold);
    }
    for(int k=0;k<5;k++) out[gid*5+k]=value[k]/(k==3?1.f:(float)horizon);
}
"""


def actor(theta):
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(5,) or not np.isfinite(theta).all():
        raise ValueError("Five finite coefficients required")
    def act(obs):
        cap,d,p=np.split(np.asarray(obs,dtype=float)[:,:-1],3,axis=1)
        deficit=1-cap/d
        lp=np.log(p); lp-=lp.mean(1,keepdims=True)
        ld=np.log(d); ld-=ld.mean(1,keepdims=True)
        return np.tanh(theta[0]*deficit+theta[1]*lp+theta[2]*ld+
                       theta[3]*deficit*lp+theta[4]*np.maximum(deficit,0)**2)
    return act


class GPU:
    def __init__(self):
        import pyopencl as cl
        self.cl=cl
        devices=[d for p in cl.get_platforms() for d in p.get_devices()
                 if d.type & cl.device_type.GPU and "NVIDIA" in d.vendor.upper()]
        if not devices: raise RuntimeError("No NVIDIA OpenCL GPU available")
        self.device=devices[0]
        self.ctx=cl.Context([self.device])
        self.queue=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.kernel=cl.Kernel(cl.Program(self.ctx,KERNEL).build(),"evaluate")
        self.seconds=0.
        print("GPU:",self.device.name,flush=True)

    def evaluate(self,theta,cfg,shocks):
        cl=self.cl; mf=cl.mem_flags
        d,p=paths(cfg,shocks)
        if d.shape[2]!=4: raise ValueError("Kernel requires four regions")
        theta=np.ascontiguousarray(theta,dtype=np.float32).reshape(-1,5)
        arrays=[theta,np.ascontiguousarray(d,dtype=np.float32),
                np.ascontiguousarray(p,dtype=np.float32),np.array(cfg["capacity"],dtype=np.float32)]
        buffers=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=a) for a in arrays]
        n=len(shocks); h=cfg["horizon"]
        out=np.empty((len(theta),n,5),dtype=np.float32)
        dst=cl.Buffer(self.ctx,mf.WRITE_ONLY,out.nbytes)
        event=self.kernel(self.queue,(len(theta)*n,),None,*buffers,np.int32(n),np.int32(h),
                          np.float32(cfg["budget"]),np.float32(cfg["depreciation"]),
                          np.float32(THRESHOLD),dst)
        event.wait()
        self.seconds+=(event.profile.end-event.profile.start)*1e-9
        cl.enqueue_copy(self.queue,out,dst).wait()
        if not np.isfinite(out).all(): raise RuntimeError("Non-finite GPU outcomes")
        return out


def train(gpu,seed,weight):
    rng=np.random.default_rng(seed+973)
    bank=shock_bank(np.arange(SPEC["train_start"]+SEEDS.index(seed)*SPEC["train_count"],
                             SPEC["train_start"]+(SEEDS.index(seed)+1)*SPEC["train_count"]),BASE)
    mu=np.zeros(5); sigma=np.full(5,SPEC["initial_sigma"])
    elites=max(2,int(SPEC["elite_fraction"]*SPEC["candidates"]))
    best=-np.inf; best_theta=None; logs=[]
    for iteration in range(SPEC["iterations"]):
        theta=np.clip(rng.normal(mu,sigma,(SPEC["candidates"],5)),
                      -SPEC["parameter_limit"],SPEC["parameter_limit"])
        if best_theta is not None: theta[0]=best_theta
        theta=theta.astype(np.float32)
        values=gpu.evaluate(theta,BASE,bank).mean(1,dtype=float)
        objective=values[:,0]+weight*values[:,2]
        idx=np.argsort(objective,kind="stable")[-elites:]
        if objective[idx[-1]]>best:
            best=float(objective[idx[-1]]); best_theta=theta[idx[-1]].copy()
        mu=theta[idx].mean(0); sigma=np.maximum(theta[idx].std(0),SPEC["min_sigma"])
        logs.append([seed,weight,iteration+1,best,float(objective.mean()),*best_theta.tolist()])
        if iteration%5==4: print(seed,weight,iteration+1,round(best,4),flush=True)
    return best_theta,logs


def compare(gpu,theta,cfg,shocks):
    result=gpu.evaluate(theta,cfg,shocks)
    for i,x in enumerate(theta):
        cpu=simulate(cfg,shocks,actor(x))
        np.testing.assert_allclose(result[i],cpu,rtol=2e-5,atol=.002)
    return result


def labels():
    return dict(scenarios=np.array(CASES),methods=np.array(METHODS),seeds=np.array(SEEDS),
                paths=PATHS,metrics=np.array(METRICS))


def evaluate(gpu,theta):
    v=np.empty((len(CASES),len(METHODS),len(SEEDS),len(PATHS),5))
    for i,case in enumerate(audit.SPEC["scenarios"]):
        cfg=dict(BASE,**case["overrides"])
        bank=shock_bank(PATHS,cfg)
        for j,models in enumerate(forward_eval.actors()):
            for k,model in enumerate(models): v[i,j,k]=simulate(cfg,bank,model)
        v[i,4]=simulate(cfg,bank,forward_eval.priority)[None]
        res=compare(gpu,theta.reshape(-1,5),cfg,bank)
        v[i,5:]=res.reshape(2,len(SEEDS),len(PATHS),5)
        print("GPU/CPU holdout matched",case["name"],flush=True)
    return v


def tables(v,dest):
    if v.shape!=(len(CASES),len(METHODS),len(SEEDS),len(PATHS),len(METRICS)) or not np.isfinite(v).all():
        raise ValueError("Invalid outcome cube")
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SPEC["bootstrap_seed"])
    rows=[]; pairs=[]
    for i,case in enumerate(CASES):
        for j,method in enumerate(METHODS):
            for k,m in enumerate(METRICS): rows.append([case,method,m,v[i,j,:,:,k].mean()])
        for a,b in [(5,0),(6,3),(6,5),(6,4),(5,4)]:
            x=v[i,a]-v[i,b]
            boot=audit.sample_shock_seed_means(x,SPEC["bootstrap_draws"],rng)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for k,m in enumerate(METRICS): pairs.append([case,METHODS[a],METHODS[b],m,x[:,:,k].mean(),lo[k],hi[k]])
    write_csv(dest/"summary.csv",["scenario","method","metric","mean"],rows)
    write_csv(dest/"contrasts.csv",["scenario","method","reference","metric","mean","boot_lo","boot_hi"],pairs)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        from scripts.verify import check_table
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            for k,val in labels().items(): np.testing.assert_array_equal(z[k],val)
            v=z["outcomes"]; theta=z["coefficients"]
        if theta.shape!=(2,len(SEEDS),5) or not np.isfinite(theta).all(): raise ValueError("Invalid actors")
        np.testing.assert_array_equal(np.load(OUT/"coefficients.npy",allow_pickle=False),theta)
        with (OUT/"training.csv").open() as f:
            log=list(csv.DictReader(f))
        if len(log)!=len(SEEDS)*len(SPEC["weights"])*SPEC["iterations"]:
            raise ValueError("Incomplete GPU training log")
        for j,w in enumerate(SPEC["weights"]):
            for k,seed in enumerate(SEEDS):
                rows=[r for r in log if int(r["seed"])==seed and float(r["weight"])==w]
                np.testing.assert_array_equal([int(r["iteration"]) for r in rows],np.arange(1,SPEC["iterations"]+1))
                scores=np.array([float(r["best_score_pp"]) for r in rows])
                if np.any(np.diff(scores)<0):raise ValueError("Nonmonotone incumbent")
                final=rows[-1]
                np.testing.assert_allclose([float(final[key]) for key in ("deficit","log_price","log_demand","interaction","deficit_squared")],theta[j,k],rtol=1e-7)
                bank=shock_bank(np.arange(SPEC["train_start"]+k*SPEC["train_count"],
                                         SPEC["train_start"]+(k+1)*SPEC["train_count"]),BASE)
                cpu=simulate(BASE,bank,actor(theta[j,k])).mean(0)
                np.testing.assert_allclose(cpu[0]+w*cpu[2],scores[-1],atol=.002,rtol=2e-5)
        # Verify frozen GPU-derived actors with CPU even in a weight-free ZIP.
        for i,case in enumerate(audit.SPEC["scenarios"]):
            cfg=dict(BASE,**case["overrides"]); bank=shock_bank(PATHS,cfg)
            for j in range(2):
                for k in range(len(SEEDS)):
                    np.testing.assert_allclose(simulate(cfg,bank,actor(theta[j,k])),v[i,5+j,k],atol=.002,rtol=2e-5)
        with tempfile.TemporaryDirectory() as tmp:
            tables(v,Path(tmp))
            for name in ("summary.csv","contrasts.csv"): check_table(Path(tmp)/name,OUT/name)
        print("GPU-search evidence verified (CPU actor replay)")
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"outcomes.npz").exists(): raise FileExistsError("Preserve existing fitted actors")
    gpu=GPU(); start=time.perf_counter()
    # Actual GPU kernel must agree with original simulator before training.
    trial=np.random.default_rng(123).normal(size=(10,5))
    compare(gpu,trial,BASE,shock_bank(np.arange(150000,150064),BASE))
    phase=gpu.seconds
    print("GPU kernel parity passed",flush=True)
    coefficients=[]; logs=[]
    for w in SPEC["weights"]:
        block=[]
        for s in SEEDS:
            x,l=train(gpu,s,w); block.append(x); logs.extend(l)
        coefficients.append(block)
    theta=np.array(coefficients)
    training_seconds=gpu.seconds-phase
    # Checkpoint frozen coefficients prior to any test paths.
    np.save(OUT/"coefficients.npy",theta,allow_pickle=False)
    write_csv(OUT/"training.csv",["seed","weight","iteration","best_score_pp","mean_score_pp",
                                  "deficit","log_price","log_demand","interaction","deficit_squared"],logs)
    (OUT/"training_device.json").write_text(json.dumps(dict(device=gpu.device.name,
        driver=gpu.device.driver_version,kernel_seconds=training_seconds,
        trials=len(SEEDS)*len(SPEC["weights"])*SPEC["iterations"]*SPEC["candidates"]*SPEC["train_count"],
        elapsed_seconds=time.perf_counter()-start),indent=2))
    v=evaluate(gpu,theta)
    tables(v,OUT)
    np.savez_compressed(OUT/"outcomes.npz",outcomes=v,coefficients=theta,**labels())
    print("Finished:",gpu.seconds,"GPU kernel seconds",flush=True)


if __name__=="__main__": main()

