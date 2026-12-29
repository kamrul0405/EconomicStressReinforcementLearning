"""Private-operator finance extension: actual GPU PPO, synthetic capital returns."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import argparse,csv,json,time,tempfile
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import gpu_ppo as gp, gpu_search as cem, forward_eval as fw, decision_audit as audit
from .stress import BASE,SEEDS,paths,shock_bank,write_csv

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/finance.json").read_text())
OUT=ROOT/"results/finance"
PATHS=np.arange(SPEC["path_start"],SPEC["path_start"]+SPEC["path_count"])
MOD=SPEC["modalities"]
GAMMA=(1+SPEC["discount_annual"])**(-.25)
M=SPEC["base_contribution"]
CASES=[x["name"] for x in SPEC["synthetic_cases"]]+["RadNet 2025Q2-2026Q3"]
METHODS=["standard_ppo","minimum_ppo","priority","equal","financial_lp","financial_ppo","balanced_ppo"]
METRICS=["coverage_pp","gap_pp","minimum_pp","weighted_pv_visits","pv_capex","npv","break_even","final3_coverage_pp","final3_gap_pp","final3_minimum_pp"]
# Same original kernel with price-aware return feature and weighted service output.
KERNEL=gp.KERNEL.replace("const float std,","const float std, __global const float *intensity,").replace(
 "out[step+8+k]=price[off+k];","out[step+8+k]=price[off+k]/intensity[k];").replace(
 "mp+=log(price[off+k]);","mp+=log(price[off+k]/intensity[k]);").replace(
 "float lp=log(price[off+k])-mp","float lp=log(price[off+k]/intensity[k])-mp").replace(
 "float served=0.f,total=0.f","float weighted=0.f,served=0.f,total=0.f").replace(
 "served+=y; total+=d;","served+=y; weighted+=y*intensity[k]; total+=d;").replace(
 "out[step+20]=served;","out[step+20]=weighted;")


def profile():
    with (ROOT/"data/radnet_quarterly.csv").open() as f:rows=list(csv.DictReader(f))
    with (ROOT/"data/radnet_payment_mix.csv").open() as f:shares={r["modality"]:float(r["payment_share_2024_pct"]) for r in csv.DictReader(f)}
    quarters=[r["quarter"] for r in rows]
    assert quarters==[f"{y}Q{q}" for y in (2024,2025,2026) for q in range(1,5) if not(y==2026 and q==4)]
    counts=np.array([[int(r[m]) for m in MOD] for r in rows])
    assert np.all(counts>0) and np.all(counts.sum(1)<=np.array([int(r["total_all_modalities"]) for r in rows]))
    base=counts[:4].mean(0); volume=base/base.sum()
    pay=np.array([shares[m] for m in MOD]);pay/=pay.sum()
    intensity=pay/volume
    np.testing.assert_allclose(intensity@volume,1.)
    cfg=dict(BASE,demand=(400*volume).tolist(),capacity=(400*volume*np.array(SPEC["capacity_ratios"])).tolist(),
            unit_price=SPEC["unit_price"])
    return cfg,intensity,counts/base,counts


def effective(obs,intensity):
    z=np.array(obs,dtype=float,copy=True)
    z[...,8:12]/=intensity
    return z


def policy(par,intensity):
    a=cem.actor(par[:5])
    return lambda obs:a(effective(obs,intensity))


def cash_components(y,base,weights,disc):
    """Incremental discounted weighted visits, capex and per-path NPV."""
    extra=np.maximum(0.,y-base)@weights
    h=y.shape[1];pv=extra@(disc**np.arange(1,h+1))
    cost=BASE["budget"]*np.sum(disc**np.arange(h))
    return pv,np.full(len(y),cost)


class GPU:
    def __init__(self):
        import pyopencl as cl
        self.cl=cl
        self.device=next(d for p in cl.get_platforms() for d in p.get_devices()
                     if d.type&cl.device_type.GPU and "NVIDIA" in d.vendor.upper())
        self.ctx=cl.Context([self.device]);self.queue=cl.CommandQueue(self.ctx)
        self.kernel=cl.Kernel(cl.Program(self.ctx,KERNEL).build(),"rollout")
        print("Finance PPO rollout:",self.device.name,flush=True)

    def run(self,par,cfg,intensity,shocks,noise):
        cl=self.cl;mf=cl.mem_flags
        d,p=paths(cfg,shocks);n,h=len(shocks),cfg["horizon"]
        arr=[par[:5],intensity,d,p,np.array(cfg["capacity"]),noise]
        arr=[np.ascontiguousarray(a,dtype=np.float32) for a in arr]
        th,wb,db,pb,cb,nb=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=a) for a in arr]
        out=np.empty((n,h,gp.W),dtype=np.float32);dst=cl.Buffer(self.ctx,mf.WRITE_ONLY,out.nbytes)
        self.kernel(self.queue,(n,),None,th,np.float32(np.exp(par[5])),wb,db,pb,cb,nb,np.int32(h),
           np.float32(cfg["budget"]),np.float32(cfg["depreciation"]),np.float32(.5),dst).wait()
        cl.enqueue_copy(self.queue,out,dst).wait()
        assert np.isfinite(out).all()
        return out


def cpu_path(cfg,demand,price,actor,intensity,noise=None,params=None):
    n,h=len(demand),demand.shape[1]-1
    cap=np.broadcast_to(np.array(cfg["capacity"],float),(n,4)).copy()
    original=cap.copy();y=[];baseline=[];serv=[];out=[]
    for t in range(h):
        obs=np.column_stack((cap,demand[:,t],price[:,t],np.full(n,t/BASE["horizon"]))).astype("f")
        if noise is None:a=actor(obs)
        else:
            adjusted=effective(obs,intensity)
            z=gp.features(adjusted)@params[:5]+np.exp(params[5])*noise[:,t]
            a=np.tanh(z)
        shares=np.exp(2*np.clip(a,-1,1));spend=cfg["budget"]*shares/shares.sum(1,keepdims=True)
        cap=cap*(1-cfg["depreciation"])+spend/price[:,t]
        yy=np.minimum(cap,demand[:,t+1]);bb=np.minimum(original*(1-cfg["depreciation"])**(t+1),demand[:,t+1])
        access=yy/demand[:,t+1]
        metrics=np.column_stack((100*yy.sum(1)/demand[:,t+1].sum(1),100*np.ptp(access,axis=1),100*access.min(1)))
        y.append(yy);baseline.append(bb);serv.append(metrics)
        if noise is not None:
            out.append(np.column_stack((adjusted,z,metrics,yy@intensity,100*(access.min(1)<.5))))
    return np.stack(y,axis=1),np.stack(baseline,axis=1),np.stack(serv,axis=1),out


def parity(gpu,cfg,w):
    rng=np.random.default_rng(1111);sh=rng.normal(size=(64,21,2,4));noise=rng.normal(size=(64,20,4))
    par=np.array([2.,-.4,.1,.8,.7,-.5]);d,p=paths(cfg,sh)
    data=gpu.run(par,cfg,w,sh,noise)
    *_,ref=cpu_path(cfg,d,p,None,w,noise,par)
    np.testing.assert_allclose(data,np.stack(ref,axis=1),rtol=2e-5,atol=.002)
    print("Financial GPU/CPU stochastic parity passed",flush=True)


def train(gpu,cfg,intensity,seed,weight):
    rng=np.random.default_rng(np.random.SeedSequence([seed,98421]));shuffle=np.random.default_rng(seed+921)
    par=np.r_[np.zeros(5),gp.SPEC["initial_logstd"]];m=np.zeros(6);v=np.zeros(6);step=0;critic=None
    n=SPEC["rollout_paths"];h=cfg["horizon"];records=[];val=shock_bank(np.arange(260000,260128),cfg)
    for upd in range(1,SPEC["updates"]+1):
        sh=rng.normal(size=(n,h+1,2,4));noise=rng.normal(size=(n,h,4))
        raw=gpu.run(par,cfg,intensity,sh,noise)
        d,_=paths(cfg,sh)
        base=np.minimum(np.array(cfg["capacity"])[None,None,:]*(1-cfg["depreciation"])**np.arange(1,h+1)[None,:,None],d[:,1:])@intensity
        extra=np.maximum(0,raw[...,20].astype(float)-base)
        reward=(GAMMA*M*extra-cfg["budget"])/cfg["budget"]+weight*raw[...,19]/100.
        F=gp.features(raw[...,:13]).reshape(-1,4,5);z=raw[...,13:17].reshape(-1,4).astype(float)
        C=gp.critic_features(raw[...,:13]).reshape(n*h,-1);ret=gp.discounted(reward,GAMMA)
        if critic is None:critic=np.linalg.solve(C.T@C+.01*np.eye(C.shape[1]),C.T@ret.ravel())
        adv=gp.gae(reward,(C@critic).reshape(n,h),GAMMA,gp.SPEC["gae_lambda"]).ravel()
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        old,_=gp.density_and_score(par,F,z);critic=np.linalg.solve(C.T@C+.01*np.eye(C.shape[1]),C.T@ret.ravel())
        lr=gp.SPEC["min_lr"]+(gp.SPEC["lr"]-gp.SPEC["min_lr"])*(1-(upd-1)/(SPEC["updates"]-1))
        for _ in range(gp.SPEC["epochs"]):
            ix=shuffle.permutation(n*h)
            for start in range(0,n*h,gp.SPEC["minibatch"]):
                ids=ix[start:start+gp.SPEC["minibatch"]];_,g,_,_=gp.ppo_objective_gradient(par,F[ids],z[ids],old[ids],adv[ids],gp.SPEC["clip"])
                g*=min(1.,gp.SPEC["max_grad_norm"]/(np.linalg.norm(g)+1e-12));step+=1
                m=.9*m+.1*g;v=.999*v+.001*g*g
                par+=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
                par[:5]=np.clip(par[:5],-gp.SPEC["parameter_limit"],gp.SPEC["parameter_limit"]);par[5]=np.clip(par[5],-3,.5)
        if upd==1 or upd%20==0:
            d,p=paths(cfg,val);y,b,s,_=cpu_path(cfg,d,p,policy(par,intensity),intensity)
            pv,cost=cash_components(y,b,intensity,GAMMA);npv=M*pv-cost
            records.append([seed,weight,upd,upd*n*h,*par.tolist(),npv.mean(),*s.mean((0,1))])
            if upd%100==0:print(seed,weight,upd,round(npv.mean(),3),flush=True)
    return par,np.array(records)


def plan(cfg,intensity,margin):
    # Four-quarter receding horizon, deterministic nominal forecast; apply only first spend.
    def act(obs):
        cap,d,p=np.split(np.asarray(obs)[:,:-1],3,axis=1)
        q=int(round(float(obs[0,-1])*BASE["horizon"]));h=min(4,cfg["horizon"]-q);n=4
        forecast=np.array(cfg["demand"])[None,:]*(1+cfg["growth"])**np.arange(q+1,q+h+1)[:,None]
        ans=[];R=np.exp(4);width=2*n+1;dec=1-cfg["depreciation"]
        for c,price0 in zip(cap,p):
            price=np.tile(cfg["unit_price"],(h,1));price[0]=price0
            A=np.zeros((3*n*h,width*h));b=np.zeros(3*n*h);eq=np.zeros((h,width*h));obj=np.zeros(width*h);bounds=[]
            for t in range(h):
                o=t*width;eq[t,o:o+n]=1
                obj[o+n:o+2*n]=-GAMMA**t*margin*intensity
                bounds.extend([(0,None)]*n+[(0,x) for x in forecast[t]]+[(0,None)])
                for i in range(n):
                    row=t*3*n+i
                    for k in range(t+1):A[row,k*width+i]=-dec**(t-k)/price[k,i]
                    A[row,o+n+i]=1;b[row]=c[i]*dec**(t+1)
                    A[row+n,o+i]=-1;A[row+n,o+2*n]=1
                    A[row+2*n,o+i]=1;A[row+2*n,o+2*n]=-R
            sol=linprog(obj,A_ub=A,b_ub=b,A_eq=eq,b_eq=np.full(h,cfg["budget"]),bounds=bounds,method="highs")
            if not sol.success:raise RuntimeError(sol.message)
            x=sol.x[:n];assert x.min()>0 and x.max()/x.min()<=R*(1+1e-7)
            ans.append(np.clip(1+.5*np.log(x/x.max()),-1,1))
        return np.stack(ans)
    return act


def case_inputs(i,cfg,factors):
    b=shock_bank(PATHS,cfg)
    if i<3:
        case=SPEC["synthetic_cases"][i];c=dict(cfg,unit_price=(np.array(cfg["unit_price"])*case["price_multiplier"]).tolist())
        d,p=paths(c,b);return c,d,p,M*case["margin_multiplier"]
    # q0 2025Q1, service Q2 2025 through Q3 2026. Held-out final 3 quarters.
    c=dict(cfg,horizon=6)
    f=factors[4:11];d=np.array(c["demand"])[None,None,:]*f[None,:,:]*np.exp(c["demand_sd"]*b[:,:7,0,:])
    p=np.array(c["unit_price"])[None,None,:]*np.exp(c["price_sd"]*b[:,:7,1,:]);return c,d,p,M


def path_metrics(cfg,d,p,actor,w,margin):
    y,b,s,_=cpu_path(cfg,d,p,actor,w);extra=np.maximum(y-b,0)@w
    pv,cost=cash_components(y,b,w,GAMMA);npv=margin*pv-cost
    if np.any(pv<=0):raise ValueError("Nonpositive incremental weighted visits; hurdle undefined")
    final=s[:,-3:].mean(1)
    out=np.column_stack((s.mean(1),pv,cost,npv,cost/pv,final))
    return out,extra


def collect(par):
    cfg,w,factors,_=profile();v=np.empty((4,len(METHODS),5,len(PATHS),len(METRICS)))
    # Retain quarterly increments (20 max) for sensitivity; NaN padding avoided.
    traces=np.zeros((4,len(METHODS),5,len(PATHS),20))
    actors=fw.actors()
    for i in range(4):
        c,d,p,margin=case_inputs(i,cfg,factors)
        groups=[actors[0],actors[3],[fw.priority]*5,[lambda obs:np.zeros((len(obs),4))]*5,
             [plan(c,w,margin)]*5,[policy(pv,w) for pv in par[0]],[policy(pv,w) for pv in par[1]]]
        for j,group in enumerate(groups):
            for k,act in enumerate(group):
                if j in (2,3,4) and k>0:
                    v[i,j,k]=v[i,j,0];traces[i,j,k]=traces[i,j,0];continue
                v[i,j,k],inc=path_metrics(c,d,p,act,w,margin);traces[i,j,k,:,:inc.shape[1]]=inc
            print(CASES[i],METHODS[j],flush=True)
    return v,traces


def tables(v,traces,dest):
    assert v.shape==(4,len(METHODS),5,len(PATHS),len(METRICS)) and np.isfinite(v).all()
    assert traces.shape==(4,len(METHODS),5,len(PATHS),20) and np.isfinite(traces).all()
    dest.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(SPEC["bootstrap_seed"])
    s=[];d=[];sens=[]
    for i,case in enumerate(CASES):
        h=6 if i==3 else 20
        for j,method in enumerate(METHODS):
            for k,m in enumerate(METRICS):s.append([case,method,m,v[i,j,:,:,k].mean()])
            for r in SPEC["discount_grid"]:
                g=(1+r)**(-.25);vis=traces[i,j,:,:,:h]@(g**np.arange(1,h+1))
                cost=BASE["budget"]*np.sum(g**np.arange(h))
                for c in SPEC["contribution_grid"]:sens.append([case,method,r,c,(c*vis-cost).mean(),cost/vis.mean()])
        for a,b in [(6,5),(5,0),(6,1),(5,4),(6,2),(6,4)]:
            x=v[i,a]-v[i,b];boot=audit.sample_shock_seed_means(x,SPEC["bootstrap_draws"],rng)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for k,m in enumerate(METRICS):d.append([case,METHODS[a],METHODS[b],m,x[:,:,k].mean(),lo[k],hi[k]])
    write_csv(dest/"summary.csv",["case","method","metric","mean"],s)
    write_csv(dest/"contrasts.csv",["case","method","reference","metric","mean","boot_lo","boot_hi"],d)
    write_csv(dest/"sensitivity.csv",["case","method","discount","contribution","mean_npv","hurdle_ratio_of_means"],sens)

HEAD=["seed","weight","update","transitions","deficit","effective_log_price","log_demand","interaction","deficit_squared","logstd","validation_npv","coverage_pp","gap_pp","minimum_pp"]
def fits():
    par=[];logs=[]
    for w in SPEC["weights"]:
        block=[]
        for seed in SEEDS:
            with np.load(OUT/f"fit-{seed}-w{w:g}.npz",allow_pickle=False) as z:
                x=z["par"];rows=z["rows"];assert np.isfinite(rows).all() and x.shape==(6,)
                np.testing.assert_array_equal(rows[:,2],np.r_[1,np.arange(20,SPEC["updates"]+1,20)])
                np.testing.assert_array_equal(rows[-1,4:10],x);assert rows[-1,3]==SPEC["updates"]*SPEC["rollout_paths"]*BASE["horizon"]
                block.append(x);logs.extend(rows.tolist())
        par.append(block)
    return np.array(par),logs


def main():
    a=argparse.ArgumentParser();a.add_argument("--verify",action="store_true");a.add_argument("--parity-only",action="store_true");args=a.parse_args()
    cfg,w,f,counts=profile()
    if args.verify:
        from scripts.verify import check_table
        par,logs=fits()
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["parameters"],par);np.testing.assert_array_equal(z["counts"],counts)
            np.testing.assert_array_equal(z["paths"],PATHS);v=z["outcomes"];tr=z["increments"]
        for i in range(4):
            c,d,p,m=case_inputs(i,cfg,f)
            for j in range(2):
                for k in range(5):
                    vals,inc=path_metrics(c,d,p,policy(par[j,k],w),w,m)
                    np.testing.assert_allclose(vals,v[i,5+j,k],rtol=2e-6,atol=2e-5)
                    np.testing.assert_allclose(inc,tr[i,5+j,k,:,:inc.shape[1]],rtol=2e-6,atol=2e-5)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);tables(v,tr,out);write_csv(out/"training.csv",HEAD,logs)
            for n in ("summary.csv","contrasts.csv","sensitivity.csv","training.csv"):check_table(out/n,OUT/n)
        print("Finance evidence verified",flush=True);return
    gpu=GPU();parity(gpu,cfg,w)
    if args.parity_only:return
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"outcomes.npz").exists():raise FileExistsError("Preserve existing outcome bank")
    t=time.perf_counter()
    for weight in SPEC["weights"]:
        for seed in SEEDS:
            file=OUT/f"fit-{seed}-w{weight:g}.npz"
            if file.exists():continue
            par,log=train(gpu,cfg,w,seed,weight);tmp=file.with_suffix(".partial.npz")
            np.savez_compressed(tmp,par=par,rows=log);tmp.replace(file)
    par,rows=fits();write_csv(OUT/"training.csv",HEAD,rows)
    (OUT/"training_device.json").write_text(json.dumps(dict(device=gpu.device.name,driver=gpu.device.driver_version,
        elapsed_seconds=time.perf_counter()-t,transitions=2*5*SPEC["rollout_paths"]*SPEC["updates"]*BASE["horizon"]),indent=2))
    v,tr=collect(par);tables(v,tr,OUT);np.savez_compressed(OUT/"outcomes.npz",outcomes=v,increments=tr,parameters=par,counts=counts,paths=PATHS)
    print("Finance experiment complete",flush=True)

if __name__=="__main__":main()

