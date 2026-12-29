"""Policy-invariant potential shaping to make delayed capital credit learnable."""
import argparse,json,time,tempfile,csv
from pathlib import Path
import numpy as np
from . import timing as t, timing_explore as te, gpu_ppo as gp
from .stress import write_csv
ROOT=t.ROOT;OUT=ROOT/"results/timing_shaping"
SPEC=json.loads((ROOT/"configs/timing_shaping.json").read_text())
H=t.H;A=t.A;K=t.K
PHI=np.array([np.sum(t.GAMMA**np.arange(1,H-q+1)) for q in range(H+1)])[:,None]*t.CASH.mean(1)[None,:]
def shaped(s,act,rew):
    q=np.arange(H)[None,:];a=(s//3)%A;b=t.NEXT[a,act]
    assert np.all(b>=0)
    return rew+t.GAMMA*PHI[q+1,b]-PHI[q,a]

def invariance():
    rng=np.random.default_rng(29031)
    for c in (K,1):
        log=rng.normal(size=(H*c*A*3,3));pr=t.probs(log,c)
        s,a,r=t.cpu_roll(pr,c,t.sample(rng,256));rr=shaped(s,a,r)
        np.testing.assert_allclose(rr@(t.GAMMA**np.arange(H)),r@(t.GAMMA**np.arange(H)),atol=3e-12)
    for rho in t.RHOS:
        _,original,_=t.backward(rho)
        trans=t.P(rho);v=np.zeros((H+1,A,3))
        for q in range(H-1,-1,-1):
            expected=(t.CASH+v[q+1]+PHI[q+1,:,None])@trans.T
            qq=np.transpose(expected[t.SAFE],(0,2,1))*t.GAMMA-t.COST[None,None,:]-PHI[q,:,None,None]
            qq=np.where(t.MASK[:,None,:],qq,-np.inf)
            np.testing.assert_allclose(qq,original[q]-PHI[q,:,None,None],atol=1e-12)
            v[q]=qq.max(-1)
    print("Shaping telescopes; Bellman action rankings unchanged",flush=True)

def train(gpu,seed,c):
    rng=np.random.default_rng(np.random.SeedSequence([seed,62519]));n=H*c*A*3
    log=np.zeros((n,3));critic=np.zeros(n);m=log.copy();v=m.copy();step=0;history=[]
    for u in range(1,SPEC["updates"]+1):
        p=t.probs(log,c);s,act,rew=gpu.run(p,c,t.sample(rng,gpu.n));r=shaped(s,act,rew)
        val=critic[s];raw=gp.gae(r,val,t.GAMMA,t.SPEC["gae_lambda"]);target=raw+val;sf=s.ravel();af=act.ravel();adv=raw.ravel()
        visits=np.bincount(sf,minlength=n);sums=np.bincount(sf,weights=target.ravel(),minlength=n)
        ix=visits>0;critic[ix]+=(sums[ix]/visits[ix]-critic[ix])*t.SPEC["critic_rate"]
        adv=(adv-adv.mean())/(adv.std()+1e-8);old=np.log(np.maximum(p[sf,af],1e-30));alpha=(u-1)/(SPEC["updates"]-1)
        lr=t.SPEC["learning_rate"]*(1-alpha)+t.SPEC["min_learning_rate"]*alpha;ent=t.SPEC["entropy_start"]*(1-alpha)+t.SPEC["entropy_end"]*alpha
        for _ in range(t.SPEC["epochs"]):
            _,g,cf=t.objective_gradient(log,c,sf,af,old,adv,t.SPEC["clip"],ent)
            g*=min(1.,.5/(np.linalg.norm(g)+1e-12));step+=1
            m=.9*m+.1*g;v=.999*v+.001*g*g;log+=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8);log=np.clip(log,-9,9)
        if u==1 or u%20==0:
            vals=t.eval_value(log,c);history.append([seed,c,u,u*gpu.n*H,*vals,cf])
            if u%100==0:print("shaped",seed,c,u,np.round(vals,3),flush=True)
    return log,np.array(history)

def fits():
    result={};hist=[]
    for c in (K,1):
        arr=[]
        for seed in t.SEEDS:
            with np.load(OUT/f"shape-{c}-{seed}.npz",allow_pickle=False) as z:
                arr.append(z["logits"]);hist.extend(z["history"].tolist())
        result[c]=np.stack(arr)
    return result,hist

def analysis(fit,dest):
    idx,x=t.analyse(fit,dest);rng=np.random.default_rng(SPEC["bootstrap_seed"]);rows=[]
    for name,src,other in [("unshaped",t.OUT,t.fits()[0]),("exploring starts",te.OUT,te.fits()[0])]:
        with np.load(src/"paths.npz",allow_pickle=False) as z:oldidx=z["index"];y=z["paths"]
        np.testing.assert_array_equal(idx,oldidx)
        for i,rho in enumerate(t.RHOS):
            for j,c in [(6,K),(7,1)]:
                keep=(idx[:,0]==i)&(idx[:,1]==j);dif=x[keep,:,0]-y[keep,:,0];n=dif.shape[1]
                boot=np.empty(SPEC["bootstrap_draws"])
                for k in range(len(boot)):boot[k]=dif[rng.integers(0,len(t.SEEDS),len(t.SEEDS))][:,rng.integers(0,n,n)].mean()
                e=np.mean([t.backward(rho,policy=t.deploy(z,c,i))[0][0,t.EMPTY].mean() for z in fit[c]])
                b=np.mean([t.backward(rho,policy=t.deploy(z,c,i))[0][0,t.EMPTY].mean() for z in other[c]])
                rows.append([rho,t.METHODS[j],name,e,b,e-b,dif.mean(),*np.quantile(boot,[.025,.975])])
    rec=[]
    for name,src in [("unshaped",t.OUT),("exploring starts",te.OUT),("shaped",dest)]:
        with (src/"persistence_counterfactuals.csv").open() as fp:r=list(csv.DictReader(fp))
        for tag,subset in [("all",r),("wait-v-invest",[z for z in r if (int(z["iid_action"])==0)!=(int(z["persistent_action"])==0)])]:
            rec.append([name,tag,len(subset),np.mean([float(z["full_pair_accuracy"]) for z in subset]),np.mean([float(z["masked_pair_accuracy"]) for z in subset])])
    write_csv(dest/"shaping_contrasts.csv",["rho","policy","reference","exact_shaped","exact_reference","exact_delta","paired_mc_delta","lo","hi"],rows)
    write_csv(dest/"switch_recovery.csv",["training","switch_type","states","full_pair_accuracy","masked_pair_accuracy"],rec)
    return idx,x

HEAD=["seed","contexts","update","transitions","iid_value","medium_value","persistent_value","clipfrac"]
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);invariance()
    if a.verify:
        from scripts.verify import check_table
        fit,h=fits()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);idx,x=analysis(fit,d)
            with np.load(OUT/"paths.npz",allow_pickle=False) as z:np.testing.assert_array_equal(idx,z["index"]);np.testing.assert_allclose(x,z["paths"],rtol=1e-7,atol=1e-8)
            write_csv(d/"training.csv",HEAD,h)
            for f in d.glob("*.csv"):check_table(f,OUT/f.name)
        print("Shaped PPO evidence verified");return
    if (OUT/"paths.npz").exists():raise FileExistsError("Preserve previous results")
    gpu=t.GPU(SPEC["rollout_paths"]);t.parity(gpu)
    clock=time.perf_counter()
    for c in (K,1):
        for seed in t.SEEDS:
            fp=OUT/f"shape-{c}-{seed}.npz"
            if fp.exists():continue
            log,h=train(gpu,seed,c);tmp=fp.with_suffix('.partial.npz');np.savez_compressed(tmp,logits=log,history=h);tmp.replace(fp)
    fit,h=fits();write_csv(OUT/"training.csv",HEAD,h)
    (OUT/"training_device.json").write_text(json.dumps({"device":gpu.device.name,"driver":gpu.device.driver_version,"transitions":2*len(t.SEEDS)*SPEC["updates"]*gpu.n*H,"kernel_seconds":gpu.seconds,"elapsed_seconds":time.perf_counter()-clock},indent=2))
    idx,x=analysis(fit,OUT);np.savez_compressed(OUT/"paths.npz",index=idx,paths=x);print("Shaping experiment complete",flush=True)
if __name__=="__main__":main()
