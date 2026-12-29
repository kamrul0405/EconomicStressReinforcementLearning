"""Fixed-commitment timing value, capital shadow values and model-free control."""
import argparse,json,time,tempfile,csv
from pathlib import Path
import numpy as np
from . import timing as t,timing_explore as te,timing_doubleq as dq
from .stress import write_csv
ROOT=t.ROOT;OUT=ROOT/"results/timing_capital";SPEC=json.loads((ROOT/"configs/timing_capital.json").read_text())
H=t.H;A=t.A;K=t.K;N=te.N
REMAIN_AFTER=t.REMAIN[t.SAFE]
CMASK=np.array([t.MASK & ((REMAIN_AFTER+1)//2<=H-q-1) for q in range(H)])
POSSIBLE=CMASK.any(-1)
REACH=[np.where((t.ASSETS.sum(1)<=q)&POSSIBLE[q])[0] for q in range(H)]
def mask(c=K):
    m=np.broadcast_to(CMASK[:,None,:,None,:],(H,c,A,3,3)).reshape(-1,3).copy()
    m[~m.any(1),0]=True # unreachable state padding only
    return m
MASK=mask()

def mandatory_dp(rho,policy=None):
    P=t.P(rho);v=np.zeros((H+1,A,3));qv=np.full((H,A,3,3),-np.inf);act=np.zeros((H,A,3),int)
    for q in range(H-1,-1,-1):
        ev=(t.CASH+v[q+1])@P.T
        x=np.transpose(ev[t.SAFE],(0,2,1))*t.GAMMA-t.COST
        qv[q]=np.where(CMASK[q,:,None,:],x,-np.inf)
        act[q]=np.argmax(qv[q],axis=-1)
        if policy is None:v[q]=np.where(POSSIBLE[q,:,None],qv[q].max(-1),0)
        else:
            assert not np.any(policy[q]*~CMASK[q,:,None,:]*POSSIBLE[q,:,None,None])
            v[q]=np.sum(policy[q]*np.where(CMASK[q,:,None,:],qv[q],0),axis=-1)
    return v,qv,t.onehot(act)

def exact_components(pol,rho):
    P=t.P(rho);mass=np.zeros((A,3));mass[t.EMPTY]=1/3;pv_cost=pv_cash=nom=0.
    for q in range(H):
        flow=mass[:,:,None]*pol[q];assert np.allclose(flow.sum(),1.)
        assert np.allclose(flow*np.broadcast_to(~t.MASK[:,None,:],flow.shape),0)
        nom+=np.sum(flow*t.COST);pv_cost+=t.GAMMA**q*np.sum(flow*t.COST)
        new=np.zeros_like(mass)
        for i in range(A):
            for ac in range(3):
                if t.NEXT[i,ac]<0:continue
                new[t.NEXT[i,ac]]+=flow[i,:,ac]@P
        pv_cash+=t.GAMMA**(q+1)*np.sum(new*t.CASH);mass=new
    return pv_cash-pv_cost,pv_cash,pv_cost,nom,float((mass*t.REMAIN[:,None]).sum())

def sim_components(pol,rho,r0,ur,ua):
    r=r0.copy();a=np.zeros(len(r0),int);capex=np.zeros(len(r0));cash=capex.copy();nom=capex.copy()
    P=np.cumsum(t.P(rho),axis=-1)
    for q in range(H):
        p=pol[q,a,r];ac=np.sum(ua[:,q,None]>np.cumsum(p,axis=-1),axis=-1).clip(0,2)
        a=t.NEXT[a,ac];assert np.all(a>=0)
        r=np.sum(ur[:,q,None]>P[r],axis=-1).clip(0,2);nom+=t.COST[ac];capex+=t.GAMMA**q*t.COST[ac];cash+=t.GAMMA**(q+1)*t.CASH[a,r]
    return np.column_stack((cash-capex,cash,capex,nom))

def beh(q1,q2,eps):
    greedy=np.argmax(np.where(MASK,q1+q2,-np.inf),axis=1)
    return eps*MASK/MASK.sum(1,keepdims=True)+(1-eps)*np.eye(3)[greedy]
def policy(q1,q2,context):
    return t.onehot(np.argmax(np.where(MASK,q1+q2,-np.inf),axis=1)).reshape(H,K,A,3,3)[:,context]
def update(q1,q2,s,a,rew,nx,done,rng,alpha):
    n=len(q1);split=rng.integers(0,2,len(s),dtype='i')==0;upd=[]
    for sel,qa,qb in [(split,q1,q2),(~split,q2,q1)]:
        st=s[sel];ac=a[sel];nxt=nx[sel];term=done[sel]
        pick=np.argmax(np.where(MASK[nxt],qa[nxt],-np.inf),axis=1)
        tar=rew[sel]+t.GAMMA*np.where(term,0,qb[nxt,pick])
        ind=st*3+ac;num=np.bincount(ind,minlength=n*3);tot=np.bincount(ind,weights=tar,minlength=n*3);ix=num>0
        v=np.zeros(n*3);v[ix]=alpha*(tot[ix]/num[ix]-qa.ravel()[ix]);upd.append(v.reshape(n,3))
    q1+=upd[0];q2+=upd[1]
def sample(rng):
    q=te.starts();rng.shuffle(q);a=np.empty(N,dtype='i')
    for j in range(H):
        ix=np.where(q==j)[0];a[ix]=rng.choice(REACH[j],size=len(ix))
    ctx,r,ur,ua=t.sample(rng,N)
    return ctx,r,q,a,ur,ua
def train(gpu,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,74013]));q1=np.zeros((H*K*A*3,3));q2=q1.copy();hist=[]
    for u in range(1,SPEC["updates"]+1):
        f=(u-1)/(SPEC["updates"]-1);eps=SPEC["eps_start"]*(1-f)+SPEC["eps_end"]*f;alpha=SPEC["alpha_start"]*(1-f)+SPEC["alpha_end"]*f
        st,a,r=gpu.run(beh(q1,q2,eps),K,sample(rng));sf,af,rf,nx,done=dq.transitions(st,a,r)
        assert len(sf)==te.ACTIVE and MASK[sf,af].all()
        # End state after final action must have exhausted budget; no loss function for pad.
        last_s=st[:,-1];last_a=t.NEXT[(last_s//3)%A,a[:,-1]]
        assert np.all(t.REMAIN[last_a]==0)
        for _ in range(SPEC["sweeps"]):update(q1,q2,sf,af,rf,nx,done,rng,alpha)
        if u==1 or u%20==0:
            v=[mandatory_dp(rho,policy(q1,q2,i))[0][0,t.EMPTY].mean() for i,rho in enumerate(t.RHOS)]
            hist.append([seed,u,u*te.ACTIVE,*v,eps])
            if u%100==0:print("committed DoubleQ",seed,u,np.round(v,3),flush=True)
    return q1,q2,np.array(hist)

def fits():
    arr=[];hist=[]
    for seed in t.SEEDS:
        with np.load(OUT/f"committed-{seed}.npz",allow_pickle=False) as z:arr.append((z["q1"],z["q2"]));hist.extend(z["history"].tolist())
    return arr,hist

def budget_value(B,rho):
    aset=np.array([(m,c) for m in range(B//2+1) for c in range(B+1) if 2*m+c<=B]);index={tuple(a):i for i,a in enumerate(aset)}
    nxt=np.array([[index.get(z,-1) for z in [(m,c),(m+1,c),(m,c+1)]] for m,c in aset]);safe=np.maximum(nxt,0)
    cash=(np.minimum(aset[:,None,:],np.array(t.SPEC["headroom"])[None,:,:])*np.array(t.SPEC["contribution"])[None,:,:]).sum(-1)
    v=np.zeros((len(aset),3));P=t.P(rho)
    for q in range(H-1,-1,-1):
        expected=(cash+v)@P.T
        qv=t.GAMMA*np.transpose(expected[safe],(0,2,1))-t.COST
        v=np.where((nxt>=0)[:,None,:],qv,-np.inf).max(-1)
    return v[0]

def analyse(fit,dest):
    dest.mkdir(parents=True,exist_ok=True);rows=[];dec=[];mismatch=[];grid=[];budget=[];ix=[];paths=[]
    rng=np.random.default_rng(SPEC["evaluation_seed"]);n=t.SPEC["evaluation_paths"];r0=rng.integers(0,3,n);ur=rng.random((n,H));ua=rng.random((n,H))
    rngb=np.random.default_rng(SPEC["bootstrap_seed"]);dqfit,_=dq.fits("exploring")
    controls=[t.controls(r)[0] for r in t.RHOS]
    methods=["early forced DP","deadline committed DP","optional DP","deadline Double Q"]
    for i,rho in enumerate(t.RHOS):
        c=controls[i];v,q,mand=mandatory_dp(rho)
        pols=[[(0,c[1])],[(0,mand)],[(0,c[0])],[(seed,policy(*z,i)) for seed,z in zip(t.SEEDS,fit)]]
        comps=[]
        for j,models in enumerate(pols):
            xx=[]
            for seed,p in models:
                ec=exact_components(p,rho);res=sim_components(p,rho,r0,ur,ua)
                if j!=2:np.testing.assert_allclose(res[:,3],t.B);assert abs(ec[3]-t.B)<1e-10
                check=(mandatory_dp(rho,p)[0] if j in (1,3) else t.backward(rho,policy=p)[0])[0,t.EMPTY].mean()
                assert abs(ec[0]-check)<1e-9
                rows.append([rho,methods[j],seed,*ec,res[:,0].mean(),np.quantile(res[:,0],.1)])
                ix.append([i,j,seed]);paths.append(res);xx.append(ec)
            comps.append(np.mean(xx,axis=0))
        for a,b,tag in [(1,0,"timing at fixed spend"),(2,1,"abandonment option"),(2,0,"total optionality"),(3,0,"learned fixed-spend timing")]:
            delta=comps[a]-comps[b]
            dic={tuple(v):p for v,p in zip(ix,paths)}
            xx=np.stack([dic[(i,a,s if a==3 else 0)][:,0]-dic[(i,b,s if b==3 else 0)][:,0] for s in t.SEEDS])
            bs=np.empty(SPEC["bootstrap_draws"])
            for j in range(len(bs)):bs[j]=xx[rngb.integers(0,len(t.SEEDS),len(t.SEEDS))][:,rngb.integers(0,n,n)].mean()
            dec.append([rho,tag,*delta,xx.mean(),*np.quantile(bs,[.025,.975])])
        for j,assume in enumerate(t.RHOS):
            dp=t.backward(rho,policy=controls[j][0])[0][0,t.EMPTY].mean()
            learned=np.mean([t.backward(rho,policy=t.deploy(z,K,j))[0][0,t.EMPTY].mean() for z in dqfit[K]])
            true=t.backward(rho)[0][0,t.EMPTY].mean()
            mismatch.append([rho,assume,dp,learned,true-dp,true-learned])
        prev=0.
        for B in SPEC["budgets"]:
            vs=budget_value(B,rho);value=vs.mean()
            if B==t.B:np.testing.assert_allclose(vs,t.backward(rho)[0][0,t.EMPTY])
            budget.append([rho,B,*vs,value,value-prev if B>0 else 0]);prev=value
    state=t.IDX[(0,1)]
    for rho in np.linspace(0,1,SPEC["persistence_grid_points"]):
        q=t.backward(rho)[1][1,state,0];grid.append([rho,q[0],q[1],q[2],q[0]-max(q[1:])])
    write_csv(dest/"capital_components.csv",["rho","policy","seed","exact_npv","pv_cash","pv_capex","nominal_spend","remaining_budget","mc_npv","p10_npv"],rows)
    write_csv(dest/"option_decomposition.csv",["rho","component","delta_npv","delta_pv_cash","delta_pv_capex","delta_nominal_spend","delta_unspent","paired_mc_delta","lo","hi"],dec)
    write_csv(dest/"regime_mismatch.csv",["true_rho","assumed_rho","dp_npv","learned_npv","dp_regret","learned_regret"],mismatch)
    write_csv(dest/"budget_shadow_value.csv",["rho","budget","value_low","value_mri","value_ct","mean_npv","discrete_marginal_npv"],budget)
    write_csv(dest/"persistence_threshold.csv",["rho","q_wait","q_mri","q_ct","wait_minus_best_invest"],grid)
    return np.array(ix),np.stack(paths)

HEAD=["seed","update","active_transitions","iid_value","medium_value","persistent_value","epsilon"]
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.verify:
        from scripts.verify import check_table
        fit,h=fits()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);idx,x=analyse(fit,d)
            with np.load(OUT/"paths.npz",allow_pickle=False) as z:np.testing.assert_array_equal(idx,z["index"]);np.testing.assert_allclose(x,z["paths"],rtol=1e-7,atol=1e-8)
            write_csv(d/"training.csv",HEAD,h)
            for fp in d.glob("*.csv"):check_table(fp,OUT/fp.name)
        print("Capital option decomposition verified");return
    if (OUT/"paths.npz").exists():raise FileExistsError("Preserve previous results")
    gpu=te.GPU();te.parity(gpu);clock=time.perf_counter()
    for seed in t.SEEDS:
        fp=OUT/f"committed-{seed}.npz"
        if fp.exists():continue
        q1,q2,h=train(gpu,seed);tmp=fp.with_suffix('.partial.npz');np.savez_compressed(tmp,q1=q1,q2=q2,history=h);tmp.replace(fp)
    fit,h=fits();write_csv(OUT/"training.csv",HEAD,h)
    (OUT/"training_device.json").write_text(json.dumps({"device":gpu.device.name,"driver":gpu.device.driver_version,"active_transitions":len(t.SEEDS)*SPEC["updates"]*te.ACTIVE,"elapsed_seconds":time.perf_counter()-clock},indent=2))
    idx,x=analyse(fit,OUT);np.savez_compressed(OUT/"paths.npz",index=idx,paths=x);print("Capital option evidence complete",flush=True)
if __name__=="__main__":main()
