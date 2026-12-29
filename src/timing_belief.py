"""History-sufficient belief-state timing, Bayes DP and model-free Double Q."""
import argparse,json,tempfile,time
from pathlib import Path
import numpy as np
from . import timing as t,timing_explore as te,timing_doubleq as dq
from .stress import write_csv
ROOT=t.ROOT;OUT=ROOT/"results/timing_belief";SPEC=json.loads((ROOT/"configs/timing_belief.json").read_text())
H=t.H;A=t.A;K=t.K;N=te.N;ACTIVE=te.ACTIVE;C=H
STAY=(1+2*t.RHOS)/3;PRIOR=np.array(SPEC["prior"])
LABELS=["DP known context","DP Bayes history","Double Q known context","Double Q reactive masked","Double Q observed history"]
def posterior(q,s):
    assert 0<=s<=q
    w=PRIOR*STAY**s*((1-STAY)/2)**(q-s)
    return w/w.sum()

def belief_backward(policy=None,rho=None):
    """Optimal belief-MDP or exact conditional evaluation of fixed history policy."""
    v=np.zeros((H+1,H+1,A,3));qvals=np.full((H,H,A,3,3),-np.inf)
    optimum=np.zeros((H,H,A,3),int)
    for q in range(H-1,-1,-1):
        for h in range(q+1):
            P=sum(w*t.P(r) for w,r in zip(posterior(q,h),t.RHOS)) if rho is None else t.P(rho)
            for r in range(3):
                qv=np.zeros((A,3))
                for rn in range(3):
                    a=t.SAFE
                    qv+=P[r,rn]*(t.CASH[a,rn]+v[q+1,h+(rn==r),a,rn])
                qv=t.GAMMA*qv-t.COST
                qv=np.where(t.MASK,qv,-np.inf)
                qvals[q,h,:,r]=qv
                optimum[q,h,:,r]=np.argmax(qv,axis=1)
                if policy is None:v[q,h,:,r]=qv.max(1)
                else:v[q,h,:,r]=np.sum(policy[q,h,:,r]*np.where(t.MASK,qv,0),axis=1)
    return v,qvals,t.onehot(optimum)

def history_policy(q1,q2):
    return t.onehot(dq.greedy(q1+q2,C)).reshape(H,H,A,3,3)

def eval_value(pol):
    return np.array([belief_backward(pol,r)[0][0,0,t.EMPTY].mean() for r in t.RHOS])

def trajectories(pol,rho,reg0,ur,ua):
    n=len(reg0);r=reg0.copy();hist=np.zeros(n,dtype=int);asset=np.zeros(n,dtype=int);npv=np.zeros(n);spend=np.zeros(n);first=np.full(n,H);fw=np.zeros(n,bool);waits=np.zeros(n)
    cdf=np.cumsum(t.P(rho),axis=-1)
    for j in range(H):
        p=pol[j,hist,asset,r];a=np.sum(ua[:,j,None]>np.cumsum(p,axis=-1),axis=-1).clip(0,2)
        assert np.all(t.NEXT[asset,a]>=0)
        if j==0:fw=a==0
        first=np.where((first==H)&(a!=0),j,first);spend+=t.COST[a];waits+=(a==0)&t.MASK[asset,1:].any(1)
        asset=t.NEXT[asset,a];rn=np.sum(ur[:,j,None]>cdf[r],axis=-1).clip(0,2);hist+=(rn==r);r=rn
        npv+=t.GAMMA**j*(-t.COST[a]+t.GAMMA*t.CASH[asset,r])
    return np.column_stack((npv,spend,first,fw&(first<H),waits,npv<0,asset))

KERNEL=te.KERNEL.replace("__global const int *start_a,","__global const int *start_a,__global const int *start_h,").replace("int a=start_a[p];int r=initial[p];","int a=start_a[p];int r=initial[p];int h=start_h[p];").replace("(PC==1?0:k)","h").replace("a=j;r=rn;","a=j;h+=(r==rn);r=rn;")
class GPU:
    def __init__(self):
        import pyopencl as cl
        self.cl=cl;self.n=N
        self.device=next(d for p in cl.get_platforms() for d in p.get_devices() if d.type&cl.device_type.GPU and "NVIDIA" in d.vendor.upper())
        self.ctx=cl.Context([self.device]);self.q=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.kernel=cl.Kernel(cl.Program(self.ctx,KERNEL).build(),"rollout");mf=cl.mem_flags
        self.const=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(x)) for x in (t.NEXT,t.CASH.astype('f'),t.CDF)]
        self.samples=[cl.Buffer(self.ctx,mf.READ_ONLY,size=s) for s in (N*4,N*4,N*4,N*4,N*4,N*H*4,N*H*4)]
        self.out=[cl.Buffer(self.ctx,mf.WRITE_ONLY,size=N*H*4) for _ in range(3)]
        self.outarr=[np.empty((N,H),dtype='i'),np.empty((N,H),dtype='i'),np.empty((N,H),dtype='f')]
        self.param=cl.Buffer(self.ctx,mf.READ_ONLY,size=H*C*A*3*3*4)
        print("History-aware GPU:",self.device.name,flush=True)
    def run(self,prob,samples):
        cl=self.cl;cl.enqueue_copy(self.q,self.param,np.ascontiguousarray(prob,dtype='f'))
        for buf,x in zip(self.samples,samples):cl.enqueue_copy(self.q,buf,np.ascontiguousarray(x))
        self.kernel(self.q,(N,),None,self.param,*self.const,*self.samples,np.int32(H),np.int32(A),np.int32(C),np.float32(t.GAMMA),*self.out).wait()
        for x,b in zip(self.outarr,self.out):cl.enqueue_copy(self.q,x,b).wait()
        assert np.count_nonzero(self.outarr[0]>=0)==ACTIVE and np.isfinite(self.outarr[2]).all()
        return tuple(x.copy() for x in self.outarr)

def sample(rng):
    q=te.starts();rng.shuffle(q);a=np.empty(N,dtype='i')
    for j in range(H):
        ix=np.where(q==j)[0];a[ix]=rng.choice(te.REACHABLE[j],size=len(ix))
    ctx,r,ur,ua=t.sample(rng,N)
    h=rng.binomial(q,STAY[ctx]).astype('i')
    return ctx,r,q,a,h,ur,ua

def cpu(prob,samples):
    ctx,r,qt,a,h,ur,ua=samples;r=r.copy();a=a.copy();h=h.copy();s=np.full((N,H),-1);act=s.copy();rew=np.zeros((N,H))
    for q in range(H):
        ii=np.where(qt<=q)[0]
        st=t.idx_state(q,h[ii],a[ii],r[ii],C);x=prob[st].astype('f')
        ac=np.where(ua[ii,q]<x[:,0],0,np.where(ua[ii,q]<x[:,0]+x[:,1],1,2))
        a[ii]=t.NEXT[a[ii],ac];assert np.all(a[ii]>=0)
        cdf=t.CDF[ctx[ii],r[ii]];rn=np.where(ur[ii,q]<cdf[:,0],0,np.where(ur[ii,q]<cdf[:,1],1,2))
        h[ii]+=(rn==r[ii]);r[ii]=rn;s[ii,q]=st;act[ii,q]=ac;rew[ii,q]=-t.COST[ac]+t.GAMMA*t.CASH[a[ii],r[ii]]
    return s,act,rew

def parity(gpu):
    rng=np.random.default_rng(19030);p=t.probs(rng.normal(size=(H*C*A*3,3)),C);z=sample(rng)
    s,a,r=gpu.run(p,z);ss,aa,rr=cpu(p,z)
    np.testing.assert_array_equal(s,ss);np.testing.assert_array_equal(a,aa);np.testing.assert_allclose(r,rr,atol=3e-7)
    v,_,pol=belief_backward()
    np.testing.assert_allclose(eval_value(pol)@PRIOR,v[0,0,t.EMPTY].mean(),atol=1e-12)
    print("History GPU parity and Bayesian DP value identity verified",flush=True)

def train(gpu,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,74013]));q1=np.zeros((H*C*A*3,3));q2=q1.copy();hist=[]
    for u in range(1,SPEC["updates"]+1):
        frac=(u-1)/(SPEC["updates"]-1);eps=SPEC["eps_start"]*(1-frac)+SPEC["eps_end"]*frac;alpha=SPEC["alpha_start"]*(1-frac)+SPEC["alpha_end"]*frac
        prob=dq.behaviour(q1,q2,C,eps);st,a,r=gpu.run(prob,sample(rng));sf,af,rf,nx,done=dq.transitions(st,a,r)
        assert len(sf)==ACTIVE
        for _ in range(SPEC["sweeps"]):dq.batch_update(q1,q2,C,sf,af,rf,nx,done,rng,alpha)
        if u==1 or u%20==0:
            v=eval_value(history_policy(q1,q2));hist.append([seed,u,u*ACTIVE,*v,eps])
            if u%100==0:print("history",seed,u,np.round(v,3),flush=True)
    return q1,q2,np.array(hist)

def fits():
    pol=[];hist=[]
    for seed in t.SEEDS:
        with np.load(OUT/f"history-{seed}.npz",allow_pickle=False) as z:
            pol.append(history_policy(z["q1"],z["q2"]));hist.extend(z["history"].tolist())
    return pol,hist
def analysis(pol,dest):
    dest.mkdir(parents=True,exist_ok=True)
    _,_,bayes=belief_backward()
    rgen=np.random.default_rng(t.SPEC["evaluation_seed"]);n=t.SPEC["evaluation_paths"];r0=rgen.integers(0,3,n);ur=rgen.random((n,H));ua=rgen.random((n,H))
    fit,_=dq.fits("exploring")
    rows=[];idx=[];paths=[];vals=[]
    for i,rho in enumerate(t.RHOS):
        opt=t.controls(rho)[0][0]
        models=[[(0,np.broadcast_to(opt[:,None],(H,H,A,3,3)))],[(0,bayes)],[(seed,np.broadcast_to(t.deploy(z,K,i)[:,None],(H,H,A,3,3))) for seed,z in zip(t.SEEDS,fit[K])],[(seed,np.broadcast_to(t.deploy(z,1,i)[:,None],(H,H,A,3,3))) for seed,z in zip(t.SEEDS,fit[1])],list(zip(t.SEEDS,pol))]
        vv=[]
        for m,arr in enumerate(models):
            a=[]
            for seed,p in arr:
                v=belief_backward(p,rho)[0][0,0,t.EMPTY].mean();x=trajectories(p,rho,r0,ur,ua)
                rows.append([rho,LABELS[m],seed,v,x[:,0].mean(),x[:,1].mean(),x[:,3].mean(),x[:,4].mean()])
                idx.append([i,m,seed]);paths.append(x);a.append(v)
            vv.append(np.mean(a))
        vals.append(vv)
    vals=np.array(vals)
    summary=[[name,*vals[:,j],PRIOR@vals[:,j],PRIOR@(vals[:,0]-vals[:,j])] for j,name in enumerate(LABELS)]
    write_csv(dest/"belief_summary.csv",["policy","iid_value","medium_value","persistent_value","prior_mean","regret_to_known_dp"],summary)
    write_csv(dest/"belief_exact_paths.csv",["rho","policy","seed","exact_npv","mc_npv","mean_spend","wait_then_order_fraction","mean_feasible_wait_quarters"],rows)
    # Counterfactual posterior statistics after a run of t regime observations.
    r=[]
    for q in [1,4,8,12]:
        for h in [0,q]:
            w=posterior(q,h);r.append([q,h,*w,w@t.RHOS])
    write_csv(dest/"belief_examples.csv",["observed_transitions","same_regime","prob_iid","prob_medium","prob_persistent","posterior_mean_rho"],r)
    return np.array(idx),np.stack(paths)
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if a.verify:
        from scripts.verify import check_table
        pol,h=fits()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);idx,paths=analysis(pol,d)
            with np.load(OUT/"paths.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(idx,z["index"]);np.testing.assert_allclose(paths,z["paths"],rtol=1e-7,atol=1e-8)
            write_csv(d/"training.csv",["seed","update","active_transitions","iid_value","medium_value","persistent_value","epsilon"],h)
            for fp in d.glob("*.csv"):check_table(fp,OUT/fp.name)
        print("Belief evidence verified");return
    if (OUT/"paths.npz").exists():raise FileExistsError("Preserve belief evidence")
    gpu=GPU();parity(gpu);clock=time.perf_counter()
    for seed in t.SEEDS:
        fp=OUT/f"history-{seed}.npz"
        if fp.exists():continue
        q1,q2,h=train(gpu,seed);tmp=fp.with_suffix('.partial.npz');np.savez_compressed(tmp,q1=q1,q2=q2,history=h);tmp.replace(fp)
    pol,h=fits();write_csv(OUT/"training.csv",["seed","update","active_transitions","iid_value","medium_value","persistent_value","epsilon"],h)
    (OUT/"training_device.json").write_text(json.dumps({"device":gpu.device.name,"driver":gpu.device.driver_version,"active_transitions":len(t.SEEDS)*SPEC["updates"]*ACTIVE,"elapsed_seconds":time.perf_counter()-clock},indent=2))
    idx,paths=analysis(pol,OUT);np.savez_compressed(OUT/"paths.npz",index=idx,paths=paths);print("Belief timing evidence complete",flush=True)
if __name__=="__main__":main()
