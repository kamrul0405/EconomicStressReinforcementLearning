"""Model-free Double Q control using identical GPU-sampled financial MDP transitions."""
import argparse,json,time,tempfile,csv
from pathlib import Path
import numpy as np
from . import timing as t,timing_explore as te
from .stress import write_csv
ROOT=t.ROOT;OUT=ROOT/"results/timing_doubleq";SPEC=json.loads((ROOT/"configs/timing_doubleq.json").read_text())
H=t.H;K=t.K;A=t.A
def mask(c):return np.broadcast_to(t.MASK[None,None,:,None,:],(H,c,A,3,3)).reshape(-1,3)
def greedy(qq,c):return np.argmax(np.where(mask(c),qq,-np.inf),axis=1)
def behaviour(q1,q2,c,eps):
    m=mask(c);return eps*m/m.sum(1,keepdims=True)+(1-eps)*np.eye(3)[greedy(q1+q2,c)]
def logits(q1,q2,c):
    return np.where(np.eye(3)[greedy(q1+q2,c)]>0,0.,-1000.)
def batch_update(q1,q2,c,s,a,r,nxt,terminal,rng,alpha):
    n=len(q1);split=rng.integers(0,2,len(s),dtype=np.int8)==0
    # Both targets use pre-sweep tables. Selection and evaluation are separate.
    changes=[]
    for sel,qa,qb in [(split,q1,q2),(~split,q2,q1)]:
        st=s[sel];ac=a[sel];nx=nxt[sel];done=terminal[sel]
        action=np.argmax(np.where(mask(c)[nx],qa[nx],-np.inf),axis=1)
        target=r[sel]+t.GAMMA*np.where(done,0.,qb[nx,action])
        indices=st*3+ac;num=np.bincount(indices,minlength=n*3);total=np.bincount(indices,weights=target,minlength=n*3)
        active=num>0;update=np.zeros(n*3);update[active]=alpha*(total[active]/num[active]-qa.ravel()[active]);changes.append(update.reshape(n,3))
    q1+=changes[0];q2+=changes[1]

def transitions(st,act,rew):
    keep=st>=0
    # Episodes always terminate at last quarter, padding precedes starts.
    terminal=np.broadcast_to(np.arange(H)[None,:]==H-1,st.shape)
    nx=np.column_stack((st[:,1:],np.zeros(len(st),dtype=int)))
    return st[keep],act[keep],rew[keep],nx[keep],terminal[keep]

def train(gpu,seed,c,explore):
    rng=np.random.default_rng(np.random.SeedSequence([seed,74013]));n=H*c*A*3
    q1=np.zeros((n,3));q2=q1.copy();hist=[];seen=np.zeros(n,dtype=bool)
    for u in range(1,SPEC["updates"]+1):
        frac=(u-1)/(SPEC["updates"]-1);eps=SPEC["eps_start"]*(1-frac)+SPEC["eps_end"]*frac;alpha=SPEC["alpha_start"]*(1-frac)+SPEC["alpha_end"]*frac
        prob=behaviour(q1,q2,c,eps);x=te.sample(rng) if explore else t.sample(rng,gpu.n)
        st,a,r=gpu.run(prob,c,x);sf,af,rf,nx,done=transitions(st,a,r)
        assert len(sf)==te.ACTIVE and np.all(nx>=0);seen[sf]=True
        for _ in range(SPEC["sweeps"]):batch_update(q1,q2,c,sf,af,rf,nx,done,rng,alpha)
        if u==1 or u%20==0:
            v=t.eval_value(logits(q1,q2,c),c);hist.append([seed,c,u,u*te.ACTIVE,*v,eps,seen.sum()])
            if u%100==0:print("DoubleQ",explore,c,seed,u,np.round(v,3),flush=True)
    return q1,q2,np.array(hist)

def fits(reset):
    r={};hist=[]
    for c in (K,1):
        arr=[]
        for seed in t.SEEDS:
            with np.load(OUT/f"{reset}-{c}-{seed}.npz",allow_pickle=False) as z:
                arr.append(logits(z["q1"],z["q2"],c));hist.extend(z["history"].tolist())
        r[c]=np.stack(arr)
    return r,hist
HEAD=["seed","contexts","update","active_transitions","iid_value","medium_value","persistent_value","epsilon","visited_states"]
LABELS=["Double Q full","Double Q masked"]
def analyse(dest):
    rng=np.random.default_rng(SPEC["bootstrap_seed"]);rows=[];all_switch=[]
    for reset,ref in [("initial",t.OUT),("exploring",te.OUT)]:
        fit,h=fits(reset);d=dest/reset
        idx,x=t.analyse(fit,d,learned_labels=LABELS)
        write_csv(d/"training.csv",HEAD,h)
        with np.load(ref/"paths.npz",allow_pickle=False) as z:ri=z["index"];rx=z["paths"]
        np.testing.assert_array_equal(idx,ri)
        old=t.fits()[0] if reset=="initial" else te.fits()[0]
        for i,rho in enumerate(t.RHOS):
            for j,c in [(6,K),(7,1)]:
                keep=(idx[:,0]==i)&(idx[:,1]==j);dif=x[keep,:,0]-rx[keep,:,0];n=dif.shape[1]
                boot=np.empty(SPEC["bootstrap_draws"])
                for k in range(len(boot)):boot[k]=dif[rng.integers(0,len(t.SEEDS),len(t.SEEDS))][:,rng.integers(0,n,n)].mean()
                e=np.mean([t.backward(rho,policy=t.deploy(z,c,i))[0][0,t.EMPTY].mean() for z in fit[c]])
                b=np.mean([t.backward(rho,policy=t.deploy(z,c,i))[0][0,t.EMPTY].mean() for z in old[c]])
                rows.append([reset,rho,LABELS[j-6],e,b,e-b,dif.mean(),*np.quantile(boot,[.025,.975])])
        with (d/"persistence_counterfactuals.csv").open() as fp:rec=list(csv.DictReader(fp))
        for tag,subset in [("all",rec),("wait-v-invest",[z for z in rec if (int(z["iid_action"])==0)!=(int(z["persistent_action"])==0)])]:
            all_switch.append([reset,tag,len(subset),np.mean([float(z["full_pair_accuracy"]) for z in subset]),np.mean([float(z["masked_pair_accuracy"]) for z in subset])])
        yield reset,idx,x
    write_csv(dest/"doubleq_vs_ppo.csv",["reset","rho","policy","exact_doubleq","exact_ppo","exact_delta","paired_mc_delta","lo","hi"],rows)
    write_csv(dest/"switch_recovery.csv",["reset","switch_type","states","full_pair_accuracy","masked_pair_accuracy"],all_switch)

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            for reset,idx,x in analyse(d):
                with np.load(OUT/reset/"paths.npz",allow_pickle=False) as z:np.testing.assert_array_equal(idx,z["index"]);np.testing.assert_allclose(x,z["paths"],rtol=1e-7,atol=1e-8)
            for fp in d.rglob("*.csv"):check_table(fp,OUT/fp.relative_to(d))
        print("Double Q evidence verified");return
    if (OUT/"doubleq_vs_ppo.csv").exists():raise FileExistsError("Preserve previous evidence")
    clock=time.perf_counter();gpus=[t.GPU(t.SPEC["rollout_paths"]),te.GPU()]
    for reset,gpu,exp in zip(("initial","exploring"),gpus,(False,True)):
        for c in (K,1):
            for seed in t.SEEDS:
                fp=OUT/f"{reset}-{c}-{seed}.npz"
                if fp.exists():continue
                q1,q2,h=train(gpu,seed,c,exp);tmp=fp.with_suffix('.partial.npz');np.savez_compressed(tmp,q1=q1,q2=q2,history=h);tmp.replace(fp)
    (OUT/"training_device.json").write_text(json.dumps({"device":gpus[0].device.name,"driver":gpus[0].device.driver_version,"active_transitions":4*len(t.SEEDS)*SPEC["updates"]*te.ACTIVE,"elapsed_seconds":time.perf_counter()-clock},indent=2))
    for reset,idx,x in analyse(OUT):np.savez_compressed(OUT/reset/"paths.npz",index=idx,paths=x)
    print("Double Q experiment complete",flush=True)
if __name__=="__main__":main()
