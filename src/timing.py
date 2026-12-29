"""Controlled irreversible investment: tabular categorical PPO with GPU rollouts."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
import argparse,csv,json,time,tempfile
from pathlib import Path
import numpy as np
from . import gpu_ppo as gp
from .stress import write_csv
ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/timing.json").read_text())
OUT=ROOT/"results/timing"
H=SPEC["horizon"];B=SPEC["budget"];RHOS=np.array(SPEC["persistence"]);K=len(RHOS)
GAMMA=(1+SPEC["discount_annual"])**(-.25)
COST=np.array(SPEC["equipment_cost"],dtype=float)
ASSETS=np.array([(m,c) for m in range(B//2+1) for c in range(B+1) if 2*m+c<=B],dtype=int)
A=len(ASSETS);IDX={tuple(a):i for i,a in enumerate(ASSETS)}
EMPTY=IDX[(0,0)];REMAIN=B-ASSETS@np.array([2,1])
NEXT=np.full((A,3),-1,dtype=np.int32)
for i,(m,c) in enumerate(ASSETS):
    for a,u in enumerate([(m,c),(m+1,c),(m,c+1)]):
        NEXT[i,a]=IDX.get(u,-1)
MASK=NEXT>=0
SAFE=np.maximum(NEXT,0)
CASH=(np.minimum(ASSETS[:,None,:],np.array(SPEC["headroom"])[None,:,:])*np.array(SPEC["contribution"])[None,:,:]).sum(-1)
SEEDS=SPEC["seeds"]
METHODS=["DP adaptive","DP forced","standalone NPV","hold regime","stationary mean","wait","PPO full","PPO masked"]

def P(rho):
    return rho*np.eye(3)+(1-rho)*np.ones((3,3))/3

def backward(rho,policy=None,force=False,hold_only=False):
    """Return exact V and action Q under transition law; q indexed t,aasset,regime,action."""
    T=P(rho);v=np.zeros((H+1,A,3));q=np.empty((H,A,3,3));greedy=np.empty((H,A,3),int)
    mask=MASK.copy()
    if force:mask[:,0]&=~mask[:,1:].any(1)
    if policy is not None:
        assert policy.shape==(H,A,3,3) and np.allclose(policy.sum(-1),1) and np.all(policy>=0)
        assert not np.any(policy*np.broadcast_to(~MASK[None,:,None,:],policy.shape))
    for t in range(H-1,-1,-1):
        # cash(next) and value of continuation discounted to current quarter start.
        expected=(CASH+v[t+1])@T.T # asset,next regime -> asset,current regime
        s=np.transpose(expected[SAFE],(0,2,1))*GAMMA-COST[None,None,:]
        q[t]=np.where(mask[:,None,:],s,-np.inf)
        greedy[t]=np.argmax(q[t],axis=-1)
        if hold_only:v[t]=q[t,:,:,0]
        elif policy is None:v[t]=q[t].max(-1)
        else:v[t]=np.sum(policy[t]*np.where(MASK[:,None,:],q[t],0),axis=-1)
    return v,q,greedy

def onehot(a):return np.eye(3)[a]
def controls(rho):
    v,q,ad=backward(rho)
    vf,qf,forced=backward(rho,force=True)
    _,qh,hold=backward(1.)
    _,qs,stationary=backward(0.)
    # Optimum one purchase now, no further purchases. Reconsider next quarter.
    _,qp,project=backward(rho,hold_only=True)
    wait=np.zeros((H,A,3),int)
    return [onehot(a) for a in (ad,forced,project,hold,stationary,wait)],v,q

def probs(logits,contexts):
    x=logits.reshape(H,contexts,A,3,3)
    mask=MASK[None,None,:,None,:]
    z=np.where(mask,x,-np.inf)
    z=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return (z/z.sum(-1,keepdims=True)).reshape(-1,3)

def deploy(logits,contexts,context,greedy=True):
    p=probs(logits,contexts).reshape(H,contexts,A,3,3)[:,context if contexts>1 else 0]
    return onehot(np.argmax(p,-1)) if greedy else p

def idx_state(t,ctx,a,r,c):
    return (((t*c+ctx)*A+a)*3+r)

KERNEL=r"""
__kernel void rollout(__global const float *prob,__global const int *next,
    __global const float *cash,__global const float *cdf,
    __global const int *ctx,__global const int *initial,
    __global const float *ur,__global const float *ua,
    const int H,const int A,const int PC,const float gamma,
    __global int *states,__global int *actions,__global float *rewards){
 int p=get_global_id(0);int k=ctx[p];int a=0;int r=initial[p];
 for(int t=0;t<H;t++){
  int i=p*H+t;int s=(((t*PC+(PC==1?0:k))*A+a)*3+r);
  float u=ua[i];int act=(u<prob[s*3]?0:(u<prob[s*3]+prob[s*3+1]?1:2));
  int j=next[a*3+act];if(j<0){states[i]=-1;actions[i]=-1;rewards[i]=NAN;return;}
  float v=ur[i];int rn=(v<cdf[(k*3+r)*3]?0:(v<cdf[(k*3+r)*3+1]?1:2));
  float cost=(act==1?2.0f:(act==2?1.0f:0.0f));
  states[i]=s;actions[i]=act;rewards[i]=-cost+gamma*cash[j*3+rn];
  a=j;r=rn;
 }
}
"""
CDF=np.cumsum([P(x) for x in RHOS],axis=-1).astype('f')
def sample(rng,n):
    return (rng.integers(0,K,n,dtype='i'),rng.integers(0,3,n,dtype='i'),rng.random((n,H),dtype=np.float32),rng.random((n,H),dtype=np.float32))

def cpu_roll(prob,contexts,samples):
    ctx,r,ur,ua=samples;r=r.copy();n=len(ctx);a=np.full(n,EMPTY)
    states=np.empty((n,H),int);acts=np.empty((n,H),int);rew=np.empty((n,H))
    for t in range(H):
        s=idx_state(t,ctx if contexts>1 else 0,a,r,contexts)
        x=prob[s].astype('f')
        ac=np.where(ua[:,t]<x[:,0],0,np.where(ua[:,t]<x[:,0]+x[:,1],1,2))
        a=NEXT[a,ac];assert np.all(a>=0)
        cdf=CDF[ctx,r];r=np.where(ur[:,t]<cdf[:,0],0,np.where(ur[:,t]<cdf[:,1],1,2))
        states[:,t]=s;acts[:,t]=ac;rew[:,t]=-COST[ac]+GAMMA*CASH[a,r]
    return states,acts,rew

class GPU:
    def __init__(self,n):
        import pyopencl as cl
        self.cl=cl;self.n=n
        self.device=next(d for p in cl.get_platforms() for d in p.get_devices() if d.type&cl.device_type.GPU and "NVIDIA" in d.vendor.upper())
        self.ctx=cl.Context([self.device]);self.q=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.kernel=cl.Kernel(cl.Program(self.ctx,KERNEL).build(),"rollout")
        mf=cl.mem_flags
        self.const=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(x)) for x in (NEXT,CASH.astype('f'),CDF)]
        self.samples=[cl.Buffer(self.ctx,mf.READ_ONLY,size=s) for s in (n*4,n*4,n*H*4,n*H*4)]
        self.out=[cl.Buffer(self.ctx,mf.WRITE_ONLY,size=n*H*4) for _ in range(3)]
        self.outarr=[np.empty((n,H),dtype='i'),np.empty((n,H),dtype='i'),np.empty((n,H),dtype='f')]
        self.param=cl.Buffer(self.ctx,mf.READ_ONLY,size=H*K*A*3*3*4)
        self.seconds=0.
        print("Timing PPO GPU:",self.device.name,flush=True)
    def run(self,prob,contexts,samples):
        cl=self.cl;cl.enqueue_copy(self.q,self.param,np.ascontiguousarray(prob,dtype='f'))
        for buf,x in zip(self.samples,samples):cl.enqueue_copy(self.q,buf,np.ascontiguousarray(x))
        ev=self.kernel(self.q,(self.n,),None,self.param,*self.const,*self.samples,np.int32(H),np.int32(A),np.int32(contexts),np.float32(GAMMA),*self.out)
        ev.wait();self.seconds+=(ev.profile.end-ev.profile.start)*1e-9
        for x,b in zip(self.outarr,self.out):cl.enqueue_copy(self.q,x,b).wait()
        assert self.outarr[0].min()>=0 and np.isfinite(self.outarr[2]).all()
        return tuple(x.copy() for x in self.outarr)

def parity(gpu):
    rng=np.random.default_rng(17001)
    for contexts in (K,1):
        log=rng.normal(size=(H*contexts*A*3,3));p=probs(log,contexts)
        z=sample(rng,gpu.n);s,a,r=gpu.run(p,contexts,z);ss,aa,rr=cpu_roll(p,contexts,z)
        np.testing.assert_array_equal(s,ss);np.testing.assert_array_equal(a,aa)
        np.testing.assert_allclose(r,rr,atol=3e-7)
    print("Categorical GPU/CPU rollout parity passed",flush=True)

def objective_gradient(logits,contexts,s,a,old,adv,clip,entropy=0.):
    p=probs(logits,contexts)
    n=len(s);ns=len(p)
    lp=np.log(np.maximum(p[s,a],1e-30));ratio=np.exp(np.clip(lp-old,-30,30))
    active=((adv>=0)&(ratio<=1+clip))|((adv<0)&(ratio>=1-clip))
    w=active*ratio*adv
    actual=np.bincount(s*3+a,weights=w,minlength=ns*3).reshape(ns,3)
    by=np.bincount(s,weights=w,minlength=ns)
    g=(actual-by[:,None]*p)/n
    visit=np.bincount(s,minlength=ns)/n
    logp=np.log(np.maximum(p,1e-30));ent=-np.sum(p*logp,axis=-1)
    g+=entropy*visit[:,None]*(-p*(logp+ent[:,None]))
    obj=np.minimum(ratio*adv,np.clip(ratio,1-clip,1+clip)*adv).mean()+entropy*(visit@ent)
    return obj,g,np.mean(np.abs(ratio-1)>clip)

def eval_value(log,contexts):
    return [backward(r,policy=deploy(log,contexts,i,False))[0][0,EMPTY].mean() for i,r in enumerate(RHOS)]

def train(gpu,seed,contexts):
    rng=np.random.default_rng(np.random.SeedSequence([seed,62519]));n=H*contexts*A*3
    log=np.zeros((n,3));critic=np.zeros(n);m=np.zeros_like(log);v=m.copy();step=0;history=[]
    for u in range(1,SPEC["updates"]+1):
        p=probs(log,contexts)
        s,act,rew=gpu.run(p,contexts,sample(rng,gpu.n))
        val=critic[s]
        raw=gp.gae(rew,val,GAMMA,SPEC["gae_lambda"])
        target=raw+val;sf=s.ravel();af=act.ravel();adv=raw.ravel()
        visits=np.bincount(sf,minlength=n);sums=np.bincount(sf,weights=target.ravel(),minlength=n)
        select=visits>0;critic[select]+=(sums[select]/visits[select]-critic[select])*SPEC["critic_rate"]
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        old=np.log(np.maximum(p[sf,af],1e-30));alpha=(u-1)/(SPEC["updates"]-1)
        lr=SPEC["learning_rate"]*(1-alpha)+SPEC["min_learning_rate"]*alpha
        ent=SPEC["entropy_start"]*(1-alpha)+SPEC["entropy_end"]*alpha
        for _ in range(SPEC["epochs"]):
            _,g,clipped=objective_gradient(log,contexts,sf,af,old,adv,SPEC["clip"],ent)
            g*=min(1.,0.5/(np.linalg.norm(g)+1e-12));step+=1
            m=.9*m+.1*g;v=.999*v+.001*g*g
            log+=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            log=np.clip(log,-9,9)
        if u==1 or u%20==0:
            vals=eval_value(log,contexts)
            history.append([seed,contexts,u,u*gpu.n*H,*vals,float(clipped)])
            if u%100==0:print("training",seed,contexts,u,np.round(vals,3),flush=True)
    return log,np.array(history)

def fits():
    result={};history=[]
    for contexts in (K,1):
        r=[]
        for seed in SEEDS:
            with np.load(OUT/f"ppo-{contexts}-{seed}.npz",allow_pickle=False) as z:
                r.append(z["logits"]);history.extend(z["history"].tolist())
        result[contexts]=np.stack(r)
    return result,history

def trajectories(policy,rho,reg0,ur,ua):
    # Greedy deployed policy, matched regime innovations. Reward discount starts at t.
    n=len(reg0);r=reg0.copy();assets=np.zeros(n,dtype=int);npv=np.zeros(n);spend=np.zeros(n)
    first=np.full(n,H);first_wait=np.zeros(n,bool);waits=np.zeros(n);qgrid=np.arange(n)
    cdf=np.cumsum(P(rho),axis=-1)
    for t in range(H):
        p=policy[t,assets,r]
        a=np.sum(ua[:,t,None]>np.cumsum(p,axis=-1),axis=-1).clip(0,2)
        assert np.all(NEXT[assets,a]>=0)
        first=np.where((first==H)&(a!=0),t,first)
        if t==0:first_wait=a==0
        waits+=(a==0)&MASK[assets,1:].any(-1)
        spend+=COST[a];assets=NEXT[assets,a];r=np.sum(ur[:,t,None]>cdf[r],axis=-1).clip(0,2)
        npv+=GAMMA**t*(-COST[a]+GAMMA*CASH[assets,r])
    return np.column_stack((npv,spend,first,first_wait&(first<H),waits,npv<0,assets))

def margins(q):
    best=np.sort(q,axis=-1)
    return best[...,-1]-best[...,-2]

def analyse(fit,dest,learned_labels=None):
    labels=METHODS if learned_labels is None else METHODS[:6]+list(learned_labels)
    dest.mkdir(parents=True,exist_ok=True)
    exact=[];states=[];counter=[];paths=[];switch=[]
    rng=np.random.default_rng(SPEC["evaluation_seed"]);n=SPEC["evaluation_paths"]
    r0=rng.integers(0,3,n);ur=rng.random((n,H));ua=rng.random((n,H))
    policies={}
    for i,rho in enumerate(RHOS):
        base,v,q=controls(rho)
        methods=[[(0,p)] for p in base]+[[(seed,deploy(fit[c][j],c,i)) for j,seed in enumerate(SEEDS)] for c in (K,1)]
        for j,models in enumerate(methods):
            for seed,pol in models:
                val=backward(rho,policy=pol)[0][0,EMPTY]
                traj=trajectories(pol,rho,r0,ur,ua);paths.append([i,j,seed,traj])
                stoch=val.mean()
                if j>=6:
                    c=K if j==6 else 1;z=fit[c][SEEDS.index(seed)]
                    stoch=backward(rho,policy=deploy(z,c,i,False))[0][0,EMPTY].mean()
                exact.append([rho,labels[j],seed,*val,val.mean(),stoch,v[0,EMPTY].mean()-val.mean(),traj[:,0].mean(),np.quantile(traj[:,0],.1),traj[:,5].mean(),traj[:,1].mean(),traj[:,2].mean(),traj[:,3].mean(),traj[:,4].mean()])
        for t in range(H):
            for a,(m,c) in enumerate(ASSETS):
                if m+c>t or not MASK[a,1:].any():continue
                for r in range(3):
                    qs=q[t,a,r];ac=int(np.argmax(qs));w=qs[0]-max(qs[1:])
                    row=[rho,t,m,c,r,ac,w,float(margins(q)[t,a,r])]
                    for method in (K,1):
                        ps=np.array([deploy(z,method,i,False)[t,a,r] for z in fit[method]])
                        row.extend([*ps.mean(0),float(np.mean(np.argmax(ps,-1)==ac))])
                    states.append(row)
    low,vl,ql=controls(RHOS[0]);high,vh,qh=controls(RHOS[-1])
    lm,hm=margins(ql),margins(qh)
    for t in range(H):
        for a,(m,c) in enumerate(ASSETS):
            if m+c>t or not MASK[a,1:].any():continue
            for r in range(3):
                l=int(np.argmax(ql[t,a,r]));h=int(np.argmax(qh[t,a,r]))
                if l==h or min(lm[t,a,r],hm[t,a,r])<=SPEC["action_margin"]:continue
                line=[t,m,c,r,l,h,ql[t,a,r,0]-max(ql[t,a,r,1:]),qh[t,a,r,0]-max(qh[t,a,r,1:]),lm[t,a,r],hm[t,a,r]]
                for method in (K,1):
                    pair=[]
                    for z in fit[method]:
                        a1=int(np.argmax(deploy(z,method,0,False)[t,a,r]))
                        a2=int(np.argmax(deploy(z,method,K-1,False)[t,a,r]))
                        pair.append(a1==l and a2==h)
                    line.append(np.mean(pair))
                counter.append(line)
    # Paired effects; duplicated deterministic reference across training seeds only.
    rngb=np.random.default_rng(SPEC["bootstrap_seed"])
    dic={(i,j,s):v for i,j,s,v in paths}
    for i,rho in enumerate(RHOS):
        for a,b in [(0,1),(6,2),(6,3),(6,4),(6,7),(6,0)]:
            x=np.stack([dic[(i,a,s if a>=6 else 0)][:,0]-dic[(i,b,s if b>=6 else 0)][:,0] for s in SEEDS])
            bs=np.empty(SPEC["bootstrap_draws"])
            for k in range(len(bs)):
                bs[k]=x[rngb.integers(0,len(SEEDS),len(SEEDS))][:,rngb.integers(0,n,n)].mean()
            switch.append([rho,labels[a],labels[b],x.mean(),*np.quantile(bs,[.025,.975])])
    write_csv(dest/"exact_and_path_summary.csv",["rho","policy","seed","value_low","value_mri","value_ct","exact_npv","exact_stochastic_npv","regret","mc_npv","p10_npv","negative_fraction","mean_spend","mean_first_order_quarter_none16","wait_then_order_fraction","mean_feasible_wait_quarters"],exact)
    write_csv(dest/"state_policy.csv",["rho","quarter","mri","ct","regime","dp_action","wait_minus_invest","optimal_margin","full_p_wait","full_p_mri","full_p_ct","full_exact_action_fraction","masked_p_wait","masked_p_mri","masked_p_ct","masked_exact_action_fraction"],states)
    write_csv(dest/"persistence_counterfactuals.csv",["quarter","mri","ct","regime","iid_action","persistent_action","iid_wait_minus_invest","persistent_wait_minus_invest","iid_margin","persistent_margin","full_pair_accuracy","masked_pair_accuracy"],counter)
    write_csv(dest/"matched_contrasts.csv",["rho","policy","reference","mean","lo","hi"],switch)
    return np.array([[i,j,s] for i,j,s,_ in paths]),np.stack([p for *_,p in paths])

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");p.add_argument("--parity-only",action="store_true");a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.verify:
        from scripts.verify import check_table
        fit,h=fits()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);idx,x=analyse(fit,d)
            with np.load(OUT/"paths.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(idx,z["index"]);np.testing.assert_allclose(x,z["paths"],rtol=1e-7,atol=1e-8)
            write_csv(d/"training.csv",["seed","contexts","update","transitions","iid_value","medium_value","persistent_value","clipfrac"],h)
            for f in d.glob("*.csv"):check_table(f,OUT/f.name)
        print("Timing evidence verified");return
    gpu=GPU(SPEC["rollout_paths"]);parity(gpu)
    if a.parity_only:return
    if (OUT/"paths.npz").exists():raise FileExistsError("Preserve timing results")
    start=time.perf_counter()
    for c in (K,1):
        for seed in SEEDS:
            fp=OUT/f"ppo-{c}-{seed}.npz"
            if fp.exists():continue
            log,hist=train(gpu,seed,c);tmp=fp.with_suffix('.partial.npz')
            np.savez_compressed(tmp,logits=log,history=hist);tmp.replace(fp)
    fit,history=fits();write_csv(OUT/"training.csv",["seed","contexts","update","transitions","iid_value","medium_value","persistent_value","clipfrac"],history)
    (OUT/"training_device.json").write_text(json.dumps({"device":gpu.device.name,"driver":gpu.device.driver_version,"transitions":2*len(SEEDS)*SPEC["updates"]*gpu.n*H,"kernel_seconds":gpu.seconds,"elapsed_seconds":time.perf_counter()-start},indent=2))
    idx,x=analyse(fit,OUT);np.savez_compressed(OUT/"paths.npz",index=idx,paths=x)
    print("Timing experiment complete",flush=True)
if __name__=="__main__":main()
