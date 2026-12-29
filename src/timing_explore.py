"""Matched active-transition PPO exploring-starts ablation."""
import argparse,json,time,tempfile
from pathlib import Path
import numpy as np
from . import timing as t
from . import gpu_ppo as gp
from .stress import write_csv
ROOT=t.ROOT
SPEC=json.loads((ROOT/"configs/timing_explore.json").read_text())
OUT=ROOT/"results/timing_explore"
N=SPEC["episodes"];ACTIVE=SPEC["active_transitions_per_update"]
H=t.H;K=t.K;A=t.A
KERNEL=t.KERNEL.replace("__global const int *ctx,__global const int *initial,","__global const int *ctx,__global const int *initial,__global const int *start_t,__global const int *start_a,").replace("int a=0;int r=initial[p];","int a=start_a[p];int r=initial[p];").replace("int i=p*H+t;int s=","int i=p*H+t;if(t<start_t[p]){states[i]=-1;actions[i]=-1;rewards[i]=0.f;continue;}int s=")
REACHABLE=[np.where(t.ASSETS.sum(1)<=q)[0] for q in range(H)]

def starts():
    base=np.r_[np.zeros(SPEC["full_starts"],dtype=int),np.resize(np.arange(1,H),N-SPEC["full_starts"])]
    target=N*H-ACTIVE
    # Deterministic adjustment while retaining all late-state strata.
    delta=base.sum()-target
    while delta>0:
        ix=np.where(base>1)[0][:delta];base[ix]-=1;delta=base.sum()-target
    while delta<0:
        ix=np.where((base>0)&(base<H-1))[0][:-delta];base[ix]+=1;delta=base.sum()-target
    assert (H-base).sum()==ACTIVE and np.count_nonzero(base==0)==SPEC["full_starts"]
    return base.astype('i')

def sample(rng):
    q=starts();rng.shuffle(q)
    a=np.array([rng.choice(REACHABLE[x]) for x in q],dtype='i')
    c,r,ur,ua=t.sample(rng,N)
    return c,r,q,a,ur,ua

class GPU:
    def __init__(self):
        import pyopencl as cl
        self.cl=cl;self.n=N
        self.device=next(d for p in cl.get_platforms() for d in p.get_devices() if d.type&cl.device_type.GPU and "NVIDIA" in d.vendor.upper())
        self.ctx=cl.Context([self.device]);self.q=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.kernel=cl.Kernel(cl.Program(self.ctx,KERNEL).build(),"rollout");mf=cl.mem_flags
        self.const=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(x)) for x in (t.NEXT,t.CASH.astype('f'),t.CDF)]
        self.samples=[cl.Buffer(self.ctx,mf.READ_ONLY,size=s) for s in (N*4,N*4,N*4,N*4,N*H*4,N*H*4)]
        self.out=[cl.Buffer(self.ctx,mf.WRITE_ONLY,size=N*H*4) for _ in range(3)]
        self.outarr=[np.empty((N,H),dtype='i'),np.empty((N,H),dtype='i'),np.empty((N,H),dtype='f')]
        self.param=cl.Buffer(self.ctx,mf.READ_ONLY,size=H*K*A*3*3*4)
        self.seconds=0.
        print("Exploring-starts GPU:",self.device.name,flush=True)
    def run(self,prob,contexts,samples):
        cl=self.cl;cl.enqueue_copy(self.q,self.param,np.ascontiguousarray(prob,dtype='f'))
        for buf,x in zip(self.samples,samples):cl.enqueue_copy(self.q,buf,np.ascontiguousarray(x))
        ev=self.kernel(self.q,(N,),None,self.param,*self.const,*self.samples,np.int32(H),np.int32(A),np.int32(contexts),np.float32(t.GAMMA),*self.out)
        ev.wait();self.seconds+=(ev.profile.end-ev.profile.start)*1e-9
        for x,b in zip(self.outarr,self.out):cl.enqueue_copy(self.q,x,b).wait()
        assert np.count_nonzero(self.outarr[0]>=0)==ACTIVE and np.isfinite(self.outarr[2]).all()
        return tuple(x.copy() for x in self.outarr)

def cpu(prob,contexts,samples):
    ctx,r,qt,a,ur,ua=samples;r=r.copy();a=a.copy();s=np.full((N,H),-1);acts=s.copy();rew=np.zeros((N,H))
    for q in range(H):
        ii=np.where(qt<=q)[0]
        st=t.idx_state(q,ctx[ii] if contexts>1 else 0,a[ii],r[ii],contexts);x=prob[st].astype('f')
        ac=np.where(ua[ii,q]<x[:,0],0,np.where(ua[ii,q]<x[:,0]+x[:,1],1,2))
        a[ii]=t.NEXT[a[ii],ac];assert np.all(a[ii]>=0)
        cdf=t.CDF[ctx[ii],r[ii]];r[ii]=np.where(ur[ii,q]<cdf[:,0],0,np.where(ur[ii,q]<cdf[:,1],1,2))
        s[ii,q]=st;acts[ii,q]=ac;rew[ii,q]=-t.COST[ac]+t.GAMMA*t.CASH[a[ii],r[ii]]
    return s,acts,rew

def parity(gpu):
    rng=np.random.default_rng(18035)
    for c in (K,1):
        pr=t.probs(rng.normal(size=(H*c*A*3,3)),c);x=sample(rng)
        s,a,r=gpu.run(pr,c,x);ss,aa,rr=cpu(pr,c,x)
        np.testing.assert_array_equal(s,ss);np.testing.assert_array_equal(a,aa)
        np.testing.assert_allclose(r,rr,atol=3e-7)
    print("Exploring-starts parity and active transition count verified",flush=True)

def train(gpu,seed,c):
    rng=np.random.default_rng(np.random.SeedSequence([seed,62519]))
    n=H*c*A*3;log=np.zeros((n,3));critic=np.zeros(n);m=log.copy();v=m.copy();step=0;hist=[];seen=np.zeros(n,dtype=bool)
    for u in range(1,SPEC["updates"]+1):
        pr=t.probs(log,c);s,act,rew=gpu.run(pr,c,sample(rng))
        keep=s>=0;sf=s[keep];af=act[keep];seen[sf]=True
        val=np.where(keep,critic[np.maximum(s,0)],0.)
        raw=gp.gae(rew,val,t.GAMMA,t.SPEC["gae_lambda"]);target=(raw+val)[keep];adv=raw[keep]
        visits=np.bincount(sf,minlength=n);sums=np.bincount(sf,weights=target,minlength=n)
        ix=visits>0;critic[ix]+=(sums[ix]/visits[ix]-critic[ix])*t.SPEC["critic_rate"]
        adv=(adv-adv.mean())/(adv.std()+1e-8);old=np.log(np.maximum(pr[sf,af],1e-30))
        al=(u-1)/(SPEC["updates"]-1);lr=t.SPEC["learning_rate"]*(1-al)+t.SPEC["min_learning_rate"]*al
        ent=t.SPEC["entropy_start"]*(1-al)+t.SPEC["entropy_end"]*al
        for _ in range(t.SPEC["epochs"]):
            _,g,clipf=t.objective_gradient(log,c,sf,af,old,adv,t.SPEC["clip"],ent)
            g*=min(1.,.5/(np.linalg.norm(g)+1e-12));step+=1
            m=.9*m+.1*g;v=.999*v+.001*g*g
            log+=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8);log=np.clip(log,-9,9)
        if u==1 or u%20==0:
            vs=t.eval_value(log,c);hist.append([seed,c,u,u*ACTIVE,*vs,clipf,seen.sum()])
            if u%100==0:print("explore",seed,c,u,np.round(vs,3),"visited",seen.sum(),flush=True)
    return log,np.array(hist)

def fits():
    result={};hist=[]
    for c in(K,1):
        arr=[]
        for seed in t.SEEDS:
            with np.load(OUT/f"explore-{c}-{seed}.npz",allow_pickle=False) as z:
                arr.append(z["logits"]);hist.extend(z["history"].tolist())
        result[c]=np.stack(arr)
    return result,hist

def analysis(fit,dest):
    dest.mkdir(parents=True,exist_ok=True)
    # Reuse original fixed analysis, label PPO rows explicitly in documentation.
    idx,paths=t.analyse(fit,dest)
    prior,_=t.fits()
    rows=[];counter=[]
    rng=np.random.default_rng(SPEC["bootstrap_seed"]);n=t.SPEC["evaluation_paths"]
    with np.load(t.OUT/"paths.npz",allow_pickle=False) as z:oldidx=z["index"];oldpaths=z["paths"]
    np.testing.assert_array_equal(idx,oldidx)
    for i,rho in enumerate(t.RHOS):
        for method in (6,7):
            # Matched seed and matched environment samples. Original and exploring-starts.
            keep=(idx[:,0]==i)&(idx[:,1]==method)
            x=paths[keep,:,0]-oldpaths[keep,:,0]
            vals=np.empty(SPEC["bootstrap_draws"])
            for k in range(len(vals)):
                vals[k]=x[rng.integers(0,len(t.SEEDS),len(t.SEEDS))][:,rng.integers(0,n,n)].mean()
            c=K if method==6 else 1
            exact=np.mean([t.backward(rho,policy=t.deploy(z,c,i))[0][0,t.EMPTY].mean() for z in fit[c]])
            o=np.mean([t.backward(rho,policy=t.deploy(z,c,i))[0][0,t.EMPTY].mean() for z in prior[c]])
            rows.append([rho,t.METHODS[method],exact,o,exact-o,x.mean(),*np.quantile(vals,[.025,.975])])
    # The original analysis enumerates all decisive counterfactuals; compare directly.
    for source in [t.OUT,dest]:
        import csv
        with (source/"persistence_counterfactuals.csv").open() as fp:rec=list(csv.DictReader(fp))
        for label,sel in [("all",rec),("wait-v-invest",[r for r in rec if (int(r["iid_action"])==0)!=(int(r["persistent_action"])==0)])]:
            counter.append(["original" if source==t.OUT else "exploring",label,len(sel),np.mean([float(r["full_pair_accuracy"]) for r in sel]),np.mean([float(r["masked_pair_accuracy"]) for r in sel])])
    write_csv(dest/"exploration_contrasts.csv",["rho","policy","exact_explore","exact_original","exact_delta","paired_mc_delta","lo","hi"],rows)
    write_csv(dest/"switch_recovery.csv",["training","switch_type","states","full_pair_accuracy","masked_pair_accuracy"],counter)
    return idx,paths

HEAD=["seed","contexts","update","active_transitions","iid_value","medium_value","persistent_value","clipfrac","visited_states"]
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.verify:
        from scripts.verify import check_table
        fit,h=fits()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);idx,x=analysis(fit,d)
            with np.load(OUT/"paths.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(idx,z["index"]);np.testing.assert_allclose(x,z["paths"],rtol=1e-7,atol=1e-8)
            write_csv(d/"training.csv",HEAD,h)
            for f in d.glob("*.csv"):check_table(f,OUT/f.name)
        print("Exploring-starts evidence verified");return
    if (OUT/"paths.npz").exists():raise FileExistsError("Preserve existing results")
    gpu=GPU();parity(gpu);clock=time.perf_counter()
    for c in (K,1):
        for seed in t.SEEDS:
            fp=OUT/f"explore-{c}-{seed}.npz"
            if fp.exists():continue
            log,hist=train(gpu,seed,c);tmp=fp.with_suffix('.partial.npz');np.savez_compressed(tmp,logits=log,history=hist);tmp.replace(fp)
    fit,h=fits();write_csv(OUT/"training.csv",HEAD,h)
    (OUT/"training_device.json").write_text(json.dumps({"device":gpu.device.name,"driver":gpu.device.driver_version,"active_transitions":2*len(t.SEEDS)*SPEC["updates"]*ACTIVE,"kernel_seconds":gpu.seconds,"elapsed_seconds":time.perf_counter()-clock},indent=2))
    idx,x=analysis(fit,OUT);np.savez_compressed(OUT/"paths.npz",index=idx,paths=x);print("Exploring-starts experiment complete",flush=True)
if __name__=="__main__":main()
