"""Independent clipped PPO with OpenCL rollout simulation and analytic updates.

The five-feature mean matches the CEM policy class. No PyTorch is required;
the original CleanRL implementation and all previous evidence are untouched.
"""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
import json
import time
from pathlib import Path
import tempfile
import numpy as np
from . import decision_audit as audit, forward_eval, gpu_search as cem
from .stress import BASE, METRICS, SEEDS, THRESHOLD, paths, shock_bank, simulate, write_csv

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/gpu_ppo.json").read_text())
OUT=ROOT/"results/gpu_ppo"
PATHS=np.arange(SPEC["eval_start"],SPEC["eval_start"]+SPEC["eval_count"])
VALID=np.arange(SPEC["validation_start"],SPEC["validation_start"]+SPEC["validation_count"])
METHODS=cem.METHODS+["shared_ppo_coverage","shared_ppo_minimum"]
CASES=audit.CASES
W=22 # 13 observation values, 4 latent actions, 5 step metrics
KERNEL=r"""
__kernel void rollout(__global const float *theta, const float std,
    __global const float *demand, __global const float *price,
    __global const float *initial, __global const float *noise,
    const int H, const float budget, const float dep, const float threshold,
    __global float *out){
    int p=get_global_id(0);
    float cap[4],share[4];
    for(int k=0;k<4;k++) cap[k]=initial[k];
    for(int t=0;t<H;t++){
        int off=(p*(H+1)+t)*4, step=(p*H+t)*22;
        float md=0.f,mp=0.f,z=0.f;
        for(int k=0;k<4;k++){
            out[step+k]=cap[k];
            out[step+4+k]=demand[off+k];
            out[step+8+k]=price[off+k];
            md+=log(demand[off+k]); mp+=log(price[off+k]);
        }
        out[step+12]=(float)t/(float)H;
        md*=.25f;mp*=.25f;
        for(int k=0;k<4;k++){
            float f=1.f-cap[k]/demand[off+k];
            float lp=log(price[off+k])-mp, ld=log(demand[off+k])-md;
            float pos=fmax(f,0.f);
            float latent=theta[0]*f+theta[1]*lp+theta[2]*ld+
                theta[3]*f*lp+theta[4]*pos*pos+std*noise[(p*H+t)*4+k];
            out[step+13+k]=latent;
            share[k]=exp(2.f*tanh(latent));z+=share[k];
        }
        float served=0.f,total=0.f,lo=1.f,hi=0.f;
        for(int k=0;k<4;k++){
            cap[k]=cap[k]*(1.f-dep)+budget*share[k]/(z*price[off+k]);
            float d=demand[off+4+k], y=fmin(cap[k],d), a=y/d;
            served+=y; total+=d;lo=fmin(lo,a);hi=fmax(hi,a);
        }
        out[step+17]=100.f*served/total;
        out[step+18]=100.f*(hi-lo);
        out[step+19]=100.f*lo;
        out[step+20]=served;
        out[step+21]=100.f*(lo<threshold);
    }
}
"""


def features(obs):
    cap,d,p=np.split(np.asarray(obs,dtype=np.float64)[...,:-1],3,axis=-1)
    f=1-cap/d
    lp=np.log(p);lp-=lp.mean(-1,keepdims=True)
    ld=np.log(d);ld-=ld.mean(-1,keepdims=True)
    return np.stack((f,lp,ld,f*lp,np.maximum(f,0)**2),axis=-1)


def critic_features(obs):
    """Bounded basis on current state, with value forced to zero at horizon."""
    cap,d,p=np.split(np.asarray(obs,dtype=np.float64)[...,:-1],3,axis=-1)
    t=obs[...,-1:].astype(float)
    r=cap/d
    x=np.concatenate((np.ones_like(t),t,t*t,r,r*r,
      np.log(d/100.),np.log(p),r.min(-1,keepdims=True),r.max(-1,keepdims=True),
      (cap.sum(-1)/d.sum(-1))[...,None]),axis=-1)
    return x*(1-t)


def density_and_score(par,F,z):
    """Joint latent Gaussian log probability and analytic parameter score."""
    mu=F@par[:5]
    invvar=np.exp(-2*par[5])
    res=z-mu
    logp=-.5*(invvar*np.square(res)+2*par[5]+np.log(2*np.pi)).sum(-1)
    score_theta=np.einsum("...r,...rf->...f",res*invvar,F)
    score_sigma=(np.square(res)*invvar-1).sum(-1,keepdims=True)
    return logp,np.concatenate((score_theta,score_sigma),axis=-1)


def ppo_objective_gradient(par,F,z,old,adv,clip):
    logp,score=density_and_score(par,F,z)
    ratio=np.exp(np.clip(logp-old,-30,30))
    unclipped=ratio*adv
    clipped=np.clip(ratio,1-clip,1+clip)*adv
    # Clip only the improvement direction; retain the adverse gradient.
    active=((adv>=0)&(ratio<=1+clip))|((adv<0)&(ratio>=1-clip))
    grad=np.mean((active*unclipped)[:,None]*score,axis=0)
    kl=np.mean((ratio-1)-(logp-old))
    return np.minimum(unclipped,clipped).mean(),grad,kl,np.mean(np.abs(ratio-1)>clip)


def discounted(reward,gamma):
    ret=np.zeros_like(reward,dtype=float); acc=np.zeros(reward.shape[0])
    for t in range(reward.shape[1]-1,-1,-1):
        acc=reward[:,t]+gamma*acc;ret[:,t]=acc
    return ret


def gae(reward,value,gamma,lam):
    nxt=np.column_stack((value[:,1:],np.zeros(len(value))))
    return discounted(reward+gamma*nxt-value,gamma*lam)


class RolloutGPU:
    def __init__(self):
        # Select the already-supported NVIDIA OpenCL runtime.
        import pyopencl as cl
        self.cl=cl
        devices=[d for p in cl.get_platforms() for d in p.get_devices()
                 if d.type&cl.device_type.GPU and "NVIDIA" in d.vendor.upper()]
        if not devices:raise RuntimeError("NVIDIA OpenCL GPU unavailable")
        self.device=devices[0]
        self.ctx=cl.Context([self.device])
        self.queue=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.kernel=cl.Kernel(cl.Program(self.ctx,KERNEL).build(),"rollout")
        self.seconds=0.
        print("PPO rollout device:",self.device.name,flush=True)

    def run(self,par,cfg,shocks,noise):
        cl=self.cl;mf=cl.mem_flags
        d,p=paths(cfg,shocks);n,h=len(shocks),cfg["horizon"]
        if d.shape!=(n,h+1,4) or noise.shape!=(n,h,4):raise ValueError("Invalid rollout inputs")
        arrays=[par[:5],d,p,np.array(cfg["capacity"]),noise]
        arrays=[np.ascontiguousarray(a,dtype=np.float32) for a in arrays]
        th,db,pb,cb,nb=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=a) for a in arrays]
        out=np.empty((n,h,W),dtype=np.float32)
        dst=cl.Buffer(self.ctx,mf.WRITE_ONLY,out.nbytes)
        event=self.kernel(self.queue,(n,),None,th,np.float32(np.exp(par[5])),
              db,pb,cb,nb,np.int32(h),np.float32(cfg["budget"]),np.float32(cfg["depreciation"]),
              np.float32(THRESHOLD),dst)
        event.wait();self.seconds+=(event.profile.end-event.profile.start)*1e-9
        cl.enqueue_copy(self.queue,out,dst).wait()
        if not np.isfinite(out).all():raise RuntimeError("Non-finite rollout")
        return out


def cpu_reference(par,cfg,shocks,noise):
    d,p=paths(cfg,shocks);n,h=len(shocks),cfg["horizon"]
    cap=np.broadcast_to(np.array(cfg["capacity"],float),(n,4)).copy()
    out=np.empty((n,h,W))
    for t in range(h):
        obs=np.column_stack((cap,d[:,t],p[:,t],np.full(n,t/h))).astype("f")
        z=features(obs)@par[:5]+np.exp(par[5])*noise[:,t]
        shares=np.exp(2*np.tanh(z))
        spend=cfg["budget"]*shares/shares.sum(1,keepdims=True)
        cap=cap*(1-cfg["depreciation"])+spend/p[:,t]
        served=np.minimum(cap,d[:,t+1]);access=served/d[:,t+1]
        out[:,t]=np.column_stack((obs,z,100*served.sum(1)/d[:,t+1].sum(1),
            100*np.ptp(access,axis=1),100*access.min(1),served.sum(1),100*(access.min(1)<THRESHOLD)))
    return out


def parity(gpu):
    rng=np.random.default_rng(9123)
    for case in audit.SPEC["scenarios"]:
        cfg=dict(BASE,**case["overrides"])
        shocks=rng.normal(size=(64,21,2,4))
        noise=rng.normal(size=(64,20,4))
        par=np.array([2.,-.8,.3,.9,1.,-.4])
        raw=gpu.run(par,cfg,shocks,noise)
        np.testing.assert_allclose(raw,cpu_reference(par,cfg,shocks,noise),rtol=2e-5,atol=.002)
        # Independent existing simulator check for a zero-noise rollout.
        raw=gpu.run(par,cfg,shocks,np.zeros_like(noise))
        step=raw[...,17:];score=step.mean(1);score[:,3]*=20
        np.testing.assert_allclose(score,simulate(cfg,shocks,cem.actor(par[:5])),rtol=2e-5,atol=.002)
    print("Stochastic and deterministic GPU/CPU simulator parity passed",flush=True)


def run_fit(gpu,seed,weight):
    rng=np.random.default_rng(np.random.SeedSequence([seed,49117]))
    shuffle=np.random.default_rng(np.random.SeedSequence([seed,712]))
    par=np.r_[np.zeros(5),SPEC["initial_logstd"]]
    m=np.zeros(6);v=np.zeros(6);step=0;critic=None
    records=[];n=SPEC["rollout_paths"];h=BASE["horizon"]
    valbank=shock_bank(VALID,BASE)
    elapsed=time.perf_counter()
    for update in range(1,SPEC["updates"]+1):
        shocks=rng.normal(size=(n,h+1,2,4));noise=rng.normal(size=(n,h,4))
        data=gpu.run(par,BASE,shocks,noise)
        obs=data[...,:13];z=data[...,13:17].astype(float)
        F=features(obs).reshape(-1,4,5); z=z.reshape(-1,4)
        reward=(data[...,17].astype(float)+weight*data[...,19])/100.
        C=critic_features(obs).reshape(n*h,-1)
        ret=discounted(reward,SPEC["gamma"])
        if critic is None:
            # Initialise critic on first full batch, not on validation/test.
            critic=np.linalg.solve(C.T@C+.01*np.eye(C.shape[1]),C.T@ret.ravel())
        value=(C@critic).reshape(n,h)
        adv=gae(reward,value,SPEC["gamma"],SPEC["gae_lambda"]).ravel()
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        old,_=density_and_score(par,F,z)
        critic=np.linalg.solve(C.T@C+.01*np.eye(C.shape[1]),C.T@ret.ravel())
        lr=SPEC["min_lr"]+(SPEC["lr"]-SPEC["min_lr"])*(1-(update-1)/(SPEC["updates"]-1))
        for _ in range(SPEC["epochs"]):
            order=shuffle.permutation(n*h)
            for start in range(0,n*h,SPEC["minibatch"]):
                idx=order[start:start+SPEC["minibatch"]]
                _,g,_,_=ppo_objective_gradient(par,F[idx],z[idx],old[idx],adv[idx],SPEC["clip"])
                g*=min(1.,SPEC["max_grad_norm"]/(np.linalg.norm(g)+1e-12))
                step+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
                par+=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
                par[:5]=np.clip(par[:5],-SPEC["parameter_limit"],SPEC["parameter_limit"])
                par[5]=np.clip(par[5],-3,.5)
        if update==1 or update%20==0:
            _,_,kl,clip=ppo_objective_gradient(par,F,z,old,adv,SPEC["clip"])
            val=simulate(BASE,valbank,cem.actor(par[:5])).mean(0)
            records.append([seed,weight,update,update*n*h,*par.tolist(),float(reward.mean()),
                float(kl),float(clip),*val.tolist()])
            print(seed,weight,update,round(val[0],4),round(val[2],4),"elapsed",round(time.perf_counter()-elapsed,1),flush=True)
    return par,records


def labels():
    return dict(scenarios=np.array(CASES),methods=np.array(METHODS),seeds=np.array(SEEDS),
                paths=PATHS,metrics=np.array(METRICS))


def evaluate(par):
    old_cem=np.load(cem.OUT/"coefficients.npy",allow_pickle=False)
    v=np.empty((len(CASES),len(METHODS),len(SEEDS),len(PATHS),5))
    for i,case in enumerate(audit.SPEC["scenarios"]):
        cfg=dict(BASE,**case["overrides"]);bank=shock_bank(PATHS,cfg)
        for j,models in enumerate(forward_eval.actors()):
            for k,model in enumerate(models):v[i,j,k]=simulate(cfg,bank,model)
        v[i,4]=simulate(cfg,bank,forward_eval.priority)[None]
        for j in range(2):
            for k in range(len(SEEDS)):
                v[i,5+j,k]=simulate(cfg,bank,cem.actor(old_cem[j,k]))
                v[i,7+j,k]=simulate(cfg,bank,cem.actor(par[j,k,:5]))
        print("Held out",case["name"],flush=True)
    return v


def tables(v,dest):
    if v.shape!=(len(CASES),len(METHODS),len(SEEDS),len(PATHS),len(METRICS)) or not np.isfinite(v).all():
        raise ValueError("Invalid outcome cube")
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SPEC["bootstrap_seed"])
    rows=[];pairs=[]
    for i,case in enumerate(CASES):
        for j,method in enumerate(METHODS):
            for k,m in enumerate(METRICS):rows.append([case,method,m,v[i,j,:,:,k].mean()])
        for a,b in [(7,0),(8,3),(7,5),(8,6),(8,7),(8,4)]:
            x=v[i,a]-v[i,b]
            boot=audit.sample_shock_seed_means(x,SPEC["bootstrap_draws"],rng)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for k,m in enumerate(METRICS):pairs.append([case,METHODS[a],METHODS[b],m,x[:,:,k].mean(),lo[k],hi[k]])
    write_csv(dest/"summary.csv",["scenario","method","metric","mean"],rows)
    write_csv(dest/"contrasts.csv",["scenario","method","reference","metric","mean","boot_lo","boot_hi"],pairs)


def training_file(seed,w):
    return OUT/f"fit-{seed}-w{w:g}.npz"

HEAD=["seed","weight","update","transitions","deficit","log_price","log_demand",
      "interaction","deficit_squared","logstd","mean_train_reward","kl","clip_fraction"]+METRICS


def read_fits():
    params=[];logs=[]
    for w in SPEC["weights"]:
        block=[]
        for seed in SEEDS:
            with np.load(training_file(seed,w),allow_pickle=False) as z:
                p=z["par"];rows=z["rows"]
                assert p.shape==(6,) and np.isfinite(p).all()
                assert rows.shape==(1+SPEC["updates"]//20,len(HEAD)) and np.isfinite(rows).all()
                np.testing.assert_array_equal(rows[:,2],np.r_[1,np.arange(20,SPEC["updates"]+1,20)])
                assert rows[-1,3]==SPEC["updates"]*SPEC["rollout_paths"]*BASE["horizon"]
                np.testing.assert_array_equal(rows[-1,4:10],p)
                block.append(p);logs.extend(rows.tolist())
        params.append(block)
    return np.array(params),logs


def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");p.add_argument("--parity-only",action="store_true")
    args=p.parse_args()
    if args.verify:
        from scripts.verify import check_table
        par,logs=read_fits()
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            for k,val in labels().items():np.testing.assert_array_equal(z[k],val)
            np.testing.assert_array_equal(par,z["parameters"]);v=z["outcomes"]
        # Recompute validation and all frozen shared-policy actors on CPU.
        bank=shock_bank(VALID,BASE)
        for row in logs:
            val=simulate(BASE,bank,cem.actor(np.array(row[4:9]))).mean(0)
            np.testing.assert_allclose(val,row[13:],atol=2e-5,rtol=2e-6)
        old=np.load(cem.OUT/"coefficients.npy",allow_pickle=False)
        for i,case in enumerate(audit.SPEC["scenarios"]):
            cfg=dict(BASE,**case["overrides"]);bank=shock_bank(PATHS,cfg)
            for j in range(2):
                for k in range(len(SEEDS)):
                    np.testing.assert_allclose(simulate(cfg,bank,cem.actor(par[j,k,:5])),v[i,7+j,k],atol=2e-5,rtol=2e-6)
                    np.testing.assert_allclose(simulate(cfg,bank,cem.actor(old[j,k])),v[i,5+j,k],atol=2e-5,rtol=2e-6)
        with tempfile.TemporaryDirectory() as d:
            tables(v,Path(d));write_csv(Path(d)/"training.csv",HEAD,logs)
            for name in ("summary.csv","contrasts.csv","training.csv"):check_table(Path(d)/name,OUT/name)
        print("GPU PPO evidence verified (CPU policy replay)",flush=True);return
    gpu=RolloutGPU();parity(gpu)
    if args.parity_only:return
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"outcomes.npz").exists():raise FileExistsError("Preserve existing frozen outcomes")
    start=time.perf_counter();phase=gpu.seconds
    for w in SPEC["weights"]:
        for seed in SEEDS:
            file=training_file(seed,w)
            if file.exists():
                print("Preserving completed fit",file.name,flush=True);continue
            param,log=run_fit(gpu,seed,w)
            temp=file.with_suffix(".partial.npz")
            np.savez_compressed(temp,par=param,rows=np.array(log))
            temp.replace(file)
    par,logs=read_fits()
    write_csv(OUT/"training.csv",HEAD,logs)
    (OUT/"training_device.json").write_text(json.dumps(dict(device=gpu.device.name,
         driver=gpu.device.driver_version,gpu_kernel_seconds_this_run=gpu.seconds-phase,
         wall_seconds_this_run=time.perf_counter()-start,trained_fits=len(SEEDS)*len(SPEC["weights"]),
         transitions_all_fits=len(SEEDS)*len(SPEC["weights"])*SPEC["updates"]*SPEC["rollout_paths"]*BASE["horizon"]),indent=2))
    v=evaluate(par);tables(v,OUT)
    np.savez_compressed(OUT/"outcomes.npz",outcomes=v,parameters=par,**labels())
    print("GPU PPO training and evaluation complete",flush=True)

if __name__=="__main__":main()

