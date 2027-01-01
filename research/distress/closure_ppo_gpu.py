"""Clipped categorical PPO, matched full-context vs capacity-masked experiments.
GPU rollout, CPU exact categorical gradients; no expert actions or Bellman labels.
"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,pandas as pd,pyopencl as cl,json,time
import closure_mdp_gpu as m
H,K,A,R,U,N,NM=m.H,m.K,m.A,m.R,m.U,m.N,m.NM
PATHS=8190;UPDATES=274;SEEDS=[21,42,63,84,105]
nactive=PATHS//H*H*(H+1)//2
gamma=m.gamma;lam=.95;clip=.20;entropy=.005
kernel=r"""
__kernel void ep(__global const float *p,__global const int *s0,__global const float *ua,__global const float *ur,
 __global const int *next,__global const float *cdf,__global const float *cash,__global const float *cost,
 __global int *st,__global int *ac,__global float *rew,const int H,const int K,const int A,const int masked,const float g){
 int i=get_global_id(0);int s=s0[i],r=s%3,a=(s/3)%A,k=(s/(3*A))%K,t0=s/(3*A*K),rp=k%3,profile=k/3;
 for(int t=0;t<H;t++){
   int j=i*H+t;if(t<t0){st[j]=-1;ac[j]=-1;rew[j]=0;continue;}
   s=(((t*K+k)*A+a)*3+r);
   int ix=masked?(((t*3+rp)*A+a)*3+r):s;
   float v=ua[j];float c=0;int u=4;
   for(int j2=0;j2<5;j2++){c+=p[ix*5+j2];if(v<c){u=j2;break;}}
   // Guard final-probability roundoff; never select infeasible purchases.
   if(next[a*5+u]<0){st[j]=-2;ac[j]=-2;rew[j]=NAN;return;}
   float x=ur[j];int rn=x<cdf[(rp*3+r)*3]?0:(x<cdf[(rp*3+r)*3+1]?1:2);
   st[j]=s;ac[j]=u;
   rew[j]=-cost[u]+g*cash[((((profile*A+a)*3+r)*5+u)*3+rn)];
   a=next[a*5+u];r=rn;
 }
}
"""
class Device:
 def __init__(self):
    self.dev=next(z for p in cl.get_platforms() for z in p.get_devices() if z.type&cl.device_type.GPU and "NVIDIA" in z.vendor.upper())
    self.ctx=cl.Context([self.dev]);self.q=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE);self.sec=0.
    self.fn=cl.Kernel(cl.Program(self.ctx,kernel).build(),"ep");mf=cl.mem_flags
    self.const=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(x,dtype=typ)) for x,typ in [(m.NEXT,'i'),(m.cdf,'f'),(m.cash,'f'),(m.COST,'f')]]
    self.inputs=[cl.Buffer(self.ctx,mf.READ_ONLY,size=s) for s in [N*U*4,PATHS*4,PATHS*H*4,PATHS*H*4]]
    self.outbuf=[cl.Buffer(self.ctx,mf.WRITE_ONLY,size=PATHS*H*4) for _ in range(3)]
    self.out=[np.empty((PATHS,H),dtype=typ) for typ in ['i','i','f']]
 def sample(self,p,s,ua,ur,masked):
    for b,x in zip(self.inputs,[p,s,ua,ur]):cl.enqueue_copy(self.q,b,np.ascontiguousarray(x)).wait()
    e=self.fn(self.q,(PATHS,),None,*self.inputs,*self.const,*self.outbuf,np.int32(H),np.int32(K),np.int32(A),np.int32(masked),np.float32(gamma));e.wait(); self.sec+=(e.profile.end-e.profile.start)*1e-9
    for b,x in zip(self.outbuf,self.out):cl.enqueue_copy(self.q,x,b).wait()
    assert self.out[0].min()>=-1 and (self.out[0]>=0).sum()==nactive
    return [x.copy() for x in self.out]
def probs(z,mask):
    a=np.where(mask,z,-np.inf);x=np.exp(a-a.max(axis=1,keepdims=True));return x/x.sum(axis=1,keepdims=True)
def starts(rng):
    s=np.concatenate([rng.choice(m.valid[m.valid//(K*A*R)==t],PATHS//H) for t in range(H)]).astype('i');rng.shuffle(s);return s
def train(seed,masked,dev,obs_map=None):
    # Optional tying of observation rows; simulation and cash still use true state.
    if obs_map is not None:
        assert not masked and obs_map.shape==(N,)
        np.testing.assert_array_equal(m.state_mask,m.state_mask[obs_map])
        np.testing.assert_array_equal(obs_map,obs_map[obs_map])
    rng=np.random.default_rng(seed)
    size=NM if masked else N;mask=m.mask_mask if masked else m.state_mask
    z=np.zeros((size,U));v=np.zeros(size);mom=z.copy();rms=z.copy();step=0;hist=[]
    for u in range(UPDATES):
        p=probs(z,mask);s0=starts(rng);ua=rng.random((PATHS,H),dtype=np.float32);ur=rng.random((PATHS,H),dtype=np.float32)
        st,ac,rew=dev.sample((p if obs_map is None else p[obs_map]).astype('f'),s0,ua,ur,masked)
        active=st>=0;raw=st[active];s=m.mask_index[raw] if masked else raw
        if obs_map is not None:s=obs_map[raw]
        if u==0:
            for t in range(H-1):
                ok=active[:,t]&active[:,t+1]
                q0=st[ok,t];k=(q0//(A*R))%K;a=(q0//R)%A;r=q0%R;q1=st[ok,t+1];rn=q1%R;act=ac[ok,t]
                np.testing.assert_allclose(rew[ok,t],-m.COST[act]+gamma*m.cash[k//3,a,r,act,rn],atol=2e-7)
        a=ac[active];vmat=np.zeros_like(rew,dtype=float);vmat[active]=v[s]
        advmat=np.zeros_like(vmat);last=np.zeros(PATHS)
        for t in range(H-1,-1,-1):
            nxt=vmat[:,t+1] if t<H-1 else 0
            delta=rew[:,t]+gamma*nxt-vmat[:,t]
            last=np.where(active[:,t],delta+gamma*lam*last,0);advmat[:,t]=last
        rawadv=advmat[active];target=rawadv+v[s]
        adv=(rawadv-rawadv.mean())/(rawadv.std()+1e-8)
        old=np.log(np.maximum(p[s,a],1e-30))
        visits=np.bincount(s,minlength=size);cs=np.bincount(s,weights=target,minlength=size);valid=visits>0
        v[valid]+=.3*(cs[valid]/visits[valid]-v[valid])
        for _ in range(4):
            p=probs(z,mask);lp=np.log(np.maximum(p[s,a],1e-30));ratio=np.exp(np.clip(lp-old,-30,30))
            use=((adv>=0)&(ratio<=1+clip))|((adv<0)&(ratio>=1-clip))
            w=use*ratio*adv
            actual=np.bincount(s*U+a,weights=w,minlength=size*U).reshape(size,U)
            expected=np.bincount(s,weights=w,minlength=size)[:,None]*p
            logp=np.log(np.maximum(p,1e-30));ent=-np.sum(p*logp,axis=1)
            grad=(actual-expected)/len(s)+entropy*(visits[:,None]/len(s))*(-p*(logp+ent[:,None]))
            step+=1;mom=.9*mom+.1*grad;rms=.999*rms+.001*grad**2
            rate=.025*(1-.65*u/(UPDATES-1));z+=rate*(mom/(1-.9**step))/(np.sqrt(rms/(1-.999**step))+1e-8)
        if u in [0,49,99,149,199,249,UPDATES-1]:
            pol=np.argmax(np.where(mask,z,-np.inf),axis=1)
            if masked:pol=pol[m.mask_index]
            if obs_map is not None:pol=pol[obs_map]
            pol=pol.reshape(H,K,A,R)
            ev=np.array([m.exact(k,pol[:,k])[0] for k in range(K)])
            hist.append([u+1,(u+1)*nactive,ev.mean()])
    return z,v,pol,hist
def main():
    dev=Device();records=[];hist=[]
    print(dev.dev.name,'active/fit',nactive*UPDATES,flush=True)
    for seed in SEEDS:
      for masked in [False,True]:
        z,v,p,h=train(seed,masked,dev);name='PPO capacity-masked' if masked else 'PPO full'
        np.savez_compressed(m.O/f'closure_ppo_{seed}_{int(masked)}.npz',logits=z,critic=v,policy=p,history=np.array(h))
        for k in range(K):records.append([seed,k,name,*m.exact(k,p[:,k])])
        hist.extend([[seed,name,*a] for a in h]);print(name,seed,h[-1],flush=True)
    out=pd.DataFrame(records,columns=['seed','context','policy','npv','pv_service','npv_A','npv_B','pv_workload'])
    out['profile']=out.context//3;out['rho']=out.context%3;out.rho=out.rho.map(dict(enumerate(m.RHOS)));out['fulfilment']=out.pv_service/out.pv_workload
    out.to_csv(m.O/'closure_ppo_results.csv',index=False)
    pd.DataFrame(hist,columns=['seed','policy','update','transitions','npv']).to_csv(m.O/'closure_ppo_training.csv',index=False)
    print(out.groupby('policy')[['npv','fulfilment']].mean().to_string(),flush=True)
    print(out.groupby(['profile','rho','policy']).npv.mean().unstack().round(4).to_string(),flush=True)
    (m.O/'closure_ppo_config.json').write_text(json.dumps(dict(algorithm='clipped categorical PPO',seeds=SEEDS,rollouts=PATHS,updates=UPDATES,active_per_fit=nactive*UPDATES,active_total=nactive*UPDATES*len(SEEDS)*2,clip=clip,gae_lambda=lam,entropy=entropy,device=dev.dev.name,gpu_kernel_seconds=dev.sec),indent=2))
if __name__=='__main__':main()
