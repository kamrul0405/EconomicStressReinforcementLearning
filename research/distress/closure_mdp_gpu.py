"""A separate exploratory, data-informed competitive distress MDP.

Training observations use public reports, but policy counterfactuals are simulated.
No observed patient routing, unit contribution, or true action effects are identified.
"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,pandas as pd,pyopencl as cl,json,time
from pathlib import Path
O=Path('results');O.mkdir(exist_ok=True)
d=pd.read_csv(O/'calibration.csv' if (O/'calibration.csv').exists() else O/'matched_pairs.csv');d=d[d.cohort=='development']
occ=d.t_occ.quantile([.25,.75]).to_numpy()
event_volume=d.groupby('event_id').vol_DID.mean()
positive=event_volume[event_volume>0]
shock=np.array([0.,*np.expm1(positive.quantile([.5,.9]).to_numpy()/100)])
# All economic parameters after this point are explicit scenario assumptions.
H=6;gamma=1/1.08;RHOS=[0.,.5,.9];K=12;R=3;C=4
profiles=np.array([(a,b) for a in occ for b in occ])
assets=np.array([(a,b) for a in range(3) for b in range(3-a)]);A=len(assets);N=H*K*A*R
idx={tuple(a):i for i,a in enumerate(assets)}
EMPTY=idx[(0,0)]
actions=['wait','expand A','expand B','temporary A','temporary B'];U=len(actions)
cost=np.array([0.,.08,.08,.02,.02])
NEXT=np.array([[i,idx.get((a+1,b),-1),idx.get((a,b+1),-1),i,i] for i,(a,b) in enumerate(assets)])
MASK=NEXT>=0;safe=np.maximum(NEXT,0)
P=np.array([rho*np.eye(3)+(1-rho)*np.ones((3,3))/3 for rho in RHOS])
cdf=np.cumsum(P,axis=-1)
# Incremental demand is unitless relative to pre-event joint baseline. A initially receives 60%.
# Existing reported spare beds imperfectly proxy deployable headroom: assume 10% of nominal spare.
# Emergency overtime offers up to .12 additional workload per hospital, at negative contribution.
# This is an explicit capacity/staffing sensitivity, not a real measured unit margin.
def tables(deploy=.10,emergency=.12,overcost=.34,capcost=.08):
    c=cost.copy();c[1:3]=capcost
    cash=np.zeros((C,A,R,U,R));served=cash.copy();profitA=cash.copy();profitB=cash.copy()
    for k,oc in enumerate(profiles):
      spare=np.minimum(.4,deploy*.5*(1/oc-1))
      for a in range(A):
       for r in range(R):
        for u in range(U):
         if not MASK[a,u]:continue
         # expansions commissioned before next service period; temporary capacity lasts one period
         cap=spare+.12*assets[safe[a,u]];cap=cap.copy()
         if u in (3,4):cap[u-3]+=.08
         for rn in range(R):
          flow=shock[rn]*np.array([.6,.4])
          regular=np.minimum(flow,cap)
          rem=flow-regular;spare2=cap-regular
          # Redirect otherwise unmet volume to the other facility; equal routing opportunity per unit.
          moved=np.minimum(rem[::-1],spare2);regular+=moved;rem=rem-moved[::-1]
          overtime=np.minimum(rem,emergency)
          unit=.20*regular+(.20-overcost)*overtime-.05*moved
          cash[k,a,r,u,rn]=unit.sum()
          served[k,a,r,u,rn]=(regular+overtime).sum()
          profitA[k,a,r,u,rn]=unit[0];profitB[k,a,r,u,rn]=unit[1]
    return cash,served,profitA,profitB,c
cash,serv,profitA,profitB,COST=tables()
# Full state: year, capacity profile, persistence, expansions, current volume regime.
def bellman(k,objective="financial",pol=None,tab=None):
    cs,ss,pa,pb,cc=tables() if tab is None else tab
    profile,context=divmod(k,3)
    v=np.zeros((H+1,A,R));q=np.full((H,A,R,U),-np.inf);policy=np.zeros((H,A,R),int)
    for t in range(H-1,-1,-1):
      for a in range(A):
       for r in range(R):
        for u in range(U):
         if not MASK[a,u]:continue
         reward=cs[profile,a,r,u] if objective=="financial" else ss[profile,a,r,u]
         q[t,a,r,u]=(-cc[u] if objective=="financial" else 0)+gamma*np.dot(P[context,r],reward+v[t+1,NEXT[a,u]])
        policy[t,a,r]=np.argmax(q[t,a,r]) if pol is None else pol[t,a,r]
        v[t,a,r]=q[t,a,r,policy[t,a,r]]
    return v,q,policy
def exact(k,policy,tab=None):
    cs,ss,pa,pb,cc=tables() if tab is None else tab
    profile,context=divmod(k,3);mass=np.zeros((A,R));mass[EMPTY,2]=1
    tot=np.zeros(5)
    for t in range(H):
      nxt=np.zeros_like(mass)
      for a in range(A):
       for r in range(R):
        u=policy[t,a,r];assert MASK[a,u]
        distribution=mass[a,r]*P[context,r];nxt[NEXT[a,u]]+=distribution
        tot[0]+=gamma**(t+1)*distribution@cs[profile,a,r,u]-gamma**t*mass[a,r]*cc[u]
        tot[1]+=gamma**(t+1)*distribution@ss[profile,a,r,u]
        tot[2]+=gamma**(t+1)*distribution@pa[profile,a,r,u]-(gamma**t*mass[a,r]*cc[u] if u in (1,3) else 0)
        tot[3]+=gamma**(t+1)*distribution@pb[profile,a,r,u]-(gamma**t*mass[a,r]*cc[u] if u in (2,4) else 0)
        tot[4]+=gamma**(t+1)*distribution@shock
      mass=nxt
    assert abs(tot[0]-tot[2]-tot[3])<1e-10
    return tot
# GPU samples stochastic transitions from state/action arrays; CPU Double-Q updates.
# Random exploring starts are uniform over all reachable state/time combinations.
states=np.arange(N);r=states%R;a=(states//R)%A;k=(states//(R*A))%K;t=states//(R*A*K)
valid=states[assets[a].sum(1)<=t]
state_mask=np.broadcast_to(MASK[a],(N,U)).copy()
mask_index=(((t*3+(k%3))*A+a)*R+r)
NM=H*3*A*R;mask_mask=MASK[(np.arange(NM)//R)%A]
kernel=r"""
__kernel void step(__global const int *s,__global const int *act,__global const float *rnd,
 __global const int *next,__global const float *cdf,__global const float *cash,__global const float *cost,
 __global int *ns,__global float *rew,__global int *done,const int H,const int K,const int A,const float g){
 int i=get_global_id(0);int st=s[i],u=act[i],r=st%3,a=(st/3)%A,k=(st/(3*A))%K,t=st/(3*A*K);
 int rp=k%3,profile=k/3;float x=rnd[i];int rn=x<cdf[(rp*3+r)*3]?0:(x<cdf[(rp*3+r)*3+1]?1:2);
 int na=next[a*5+u];int nt=(t+1<H)?t+1:t;
 ns[i]=(((nt*K+k)*A+na)*3+rn);
 rew[i]=-cost[u]+g*cash[((((profile*A+a)*3+r)*5+u)*3+rn)];
 done[i]=(t+1==H);
}
"""
class Device:
 def __init__(self,n):
    self.n=n;self.device=next(z for p in cl.get_platforms() for z in p.get_devices() if z.type&cl.device_type.GPU and "NVIDIA" in z.vendor.upper())
    self.ctx=cl.Context([self.device]);self.queue=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE);self.seconds=0.
    self.fn=cl.Kernel(cl.Program(self.ctx,kernel).build(),"step");mf=cl.mem_flags
    self.const=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(x,dtype=typ)) for x,typ in [(NEXT,'i'),(cdf,'f'),(cash,'f'),(COST,'f')]]
    self.buff=[cl.Buffer(self.ctx,mf.READ_WRITE,size=n*4) for _ in range(6)]
    self.out=[np.empty(n,dtype=typ) for typ in ['i','f','i']]
 def sample(self,s,act,u):
    for b,x in zip(self.buff[:3],[s,act,u]):cl.enqueue_copy(self.queue,b,np.ascontiguousarray(x)).wait()
    ev=self.fn(self.queue,(self.n,),None,*self.buff[:3],*self.const,*self.buff[3:],np.int32(H),np.int32(K),np.int32(A),np.float32(gamma));ev.wait();self.seconds+=(ev.profile.end-ev.profile.start)*1e-9
    for x,b in zip(self.out,self.buff[3:]):cl.enqueue_copy(self.queue,x,b).wait()
    return [x.copy() for x in self.out]
def update(q1,q2,s,u,nx,rew,end,mask,rng,alpha):
    # independent estimators choose/evaluate, average per visited state-action before update
    split=rng.random(len(s))<.5
    for sel,qa,qb in [(split,q1,q2),(~split,q2,q1)]:
        ss=s[sel];aa=u[sel];nn=nx[sel]
        greedy=np.argmax(np.where(mask[nn],qa[nn],-np.inf),axis=1)
        target=rew[sel]+gamma*(1-end[sel])*qb[nn,greedy]
        ix=ss*U+aa;n=np.bincount(ix,minlength=qa.size);v=np.bincount(ix,weights=target,minlength=qa.size);good=n>0
        qa.ravel()[good]+=alpha*(v[good]/n[good]-qa.ravel()[good])
def pol(q1,q2,masked):
    mask=mask_mask if masked else state_mask
    x=np.argmax(np.where(mask,q1+q2,-np.inf),axis=-1)
    if masked:x=x[mask_index]
    return x.reshape(H,K,A,R)
def main():
    BATCH=32768;UPDATES=240;SEEDS=[21,42,63,84,105]
    dev=Device(BATCH);print(dev.device.name,'shock',shock,'occupancy',occ,flush=True)
    records=[]
    for seed in SEEDS:
     rng=np.random.default_rng(seed);x=np.zeros((N,U));y=x.copy();xm=np.zeros((NM,U));ym=xm.copy()
     for ep in range(UPDATES):
        s=rng.choice(valid,BATCH).astype('i')
        # uniform feasible action sampling; no ground-truth DP labels.
        score=np.where(state_mask[s],rng.random((BATCH,U)),-1)
        u=score.argmax(1).astype('i');rnd=rng.random(BATCH,dtype=np.float32)
        ns,rew,end=dev.sample(s,u,rnd)
        if ep==0:
          rn=ns%R;ss=s//R;aa=ss%A;kk=(ss//A)%K;rr=s%R;tt=ss//(A*K)
          np.testing.assert_allclose(rew,-COST[u]+gamma*cash[kk//3,aa,rr,u,rn],atol=2e-7)
        alpha=.40-.25*(ep/(UPDATES-1))
        # same active transition samples and same training budget for full & masked.
        update(x,y,s,u,ns,rew,end,state_mask,rng,alpha)
        update(xm,ym,mask_index[s],u,mask_index[ns],rew,end,mask_mask,rng,alpha)
     for name,model in [('Double Q full',pol(x,y,False)),('Double Q capacity-masked',pol(xm,ym,True))]:
        for k in range(K):records.append([seed,k,name,*exact(k,model[:,k])])
     np.savez_compressed(O/f'closure_q_seed_{seed}.npz',q1=x,q2=y,q1_masked=xm,q2_masked=ym)
     print('seed',seed,'transitions',UPDATES*BATCH,'full',np.mean([r[3] for r in records if r[0]==seed and r[2]=='Double Q full']),flush=True)
    for k in range(K):
        v,q,p=bellman(k);_,_,pvol=bellman(k,'service');pw=np.zeros_like(p)
        # static aggressive expansion into A then B, then no new action.
        pf=np.zeros_like(p)
        for t in range(H):
         for a in range(A):
          pf[t,a,:]=1 if t==0 and MASK[a,1] else 2 if t==1 and MASK[a,2] else 0
        for name,pp in [('Exact financial DP',p),('Service-max DP',pvol),('No response',pw),('Immediate A then B',pf)]:
            val=exact(k,pp)
            if name=='Exact financial DP':np.testing.assert_allclose(val[0],v[0,EMPTY,2],atol=1e-9)
            records.append([0,k,name,*val])
    out=pd.DataFrame(records,columns=['seed','context','policy','npv','pv_service','npv_A','npv_B','pv_workload'])
    out['profile']=out.context//3;out['rho']=out.context%3;out.rho=out.rho.map(dict(enumerate(RHOS)))
    out['fulfilment']=out.pv_service/out.pv_workload
    out.to_csv(O/'closure_mdp_results.csv',index=False)
    print(out.groupby('policy')[['npv','fulfilment','npv_A','npv_B']].mean().to_string(),flush=True)
    print('by context',out.groupby(['profile','rho','policy']).npv.mean().unstack().round(3).to_string(),flush=True)
    # Do not draw inference from chosen economics; vary deployable capacity, contribution penalty and capital cost.
    sensitivity=[]
    for deploy in [.05,.10,.20]:
     for penalty in [.25,.34,.45]:
      for capex in [.05,.08,.12]:
       tab=tables(deploy=deploy,overcost=penalty,capcost=capex)
       for k in range(K):
        v,q,pol0=bellman(k,tab=tab);values=exact(k,pol0,tab=tab)
        null=exact(k,np.zeros_like(pol0),tab=tab)
        sensitivity.append([deploy,penalty,capex,k,values[0],null[0],values[0]-null[0],values[1]/values[4],int(pol0[0,EMPTY,2])])
    pd.DataFrame(sensitivity,columns=['deployable_spare_fraction','overtime_cost','expansion_cost','context','optimal_npv','no_response_npv','flexibility_value','service_fulfilment','initial_action']).to_csv(O/'closure_mdp_sensitivity.csv',index=False)
    meta=dict(horizon=H,discount=gamma,occupancy_profiles=profiles.tolist(),shock_magnitudes=shock.tolist(),rho=RHOS,seed=SEEDS,batch=BATCH,updates=UPDATES,unique_gpu_transitions=UPDATES*BATCH*len(SEEDS),device=dev.device.name,gpu_kernel_seconds=dev.seconds,note='Derived scenario magnitudes from historical positive matched growth, not actual annual displaced patient flows. Counterfactual financial parameters assumed.')
    (O/'closure_mdp_config.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=="__main__":main()

