"""Value of capacity information before and after committing to an action.
Finite, deterministic observations preserve a uniform prior on compatible profiles.
This is a model-based benchmark. No test observations are used to train agents."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import argparse,json
from functools import lru_cache
D=Path('results')
H=6
g=1/1.08
rhos=np.array([0.,.5,.9])
P=np.array([r*np.eye(3)+(1-r)/3 for r in rhos])
assets=np.array([(a,b) for a in range(3) for b in range(3-a)])
lookup={tuple(k):j for j,k in enumerate(assets)}
nextk=np.array([[i,lookup.get((a+1,b),-1),lookup.get((a,b+1),-1),i,i] for i,(a,b) in enumerate(assets)])
ok=nextk>=0
# State subsets are masks 1...15. Zero is unused.
bits=2**np.arange(4)
prior=(np.arange(16)[:,None]&bits)>0
weights=prior/np.maximum(1,prior.sum(1,keepdims=True))
def setup(market,deploy,extra,build):
    if market=='US':
        f=pd.read_csv(D/'calibration.csv').query('cohort=="development"')
        occ=f.t_occ.quantile([.25,.75]).values
        v=f.groupby('event_id').vol_DID.mean()
        shock=np.r_[0,np.expm1(v[v>0].quantile([.5,.9]).values/100)]
    else:
        c=json.loads((D/'nhs_calibration.json').read_text())
        occ=c['occ'];shock=np.array(c['shock'])
    # Arrays indexed by true profile, installed assets, action, next workload, provider.
    spare=np.minimum(.4,.5*deploy*(1/np.array(list(product(occ,repeat=2)))-1))
    temp=np.array([[0,0],[0,0],[0,0],[.08,0],[0,.08]])
    cap=spare[:,None,None,None,:]+(.12*assets[nextk.clip(min=0)]+temp)[None,:,:,None,:]
    need=shock[:,None]*np.array([.6,.4])
    local=np.minimum(need,cap)
    redirected=np.minimum((need-local)[...,::-1],cap-local)
    emergency=np.clip(need-local-redirected[...,::-1],0,.12)
    reg=local+redirected
    served=(reg+emergency).sum(-1)
    cash=(.2*reg+(.2-extra)*emergency-.05*redirected).sum(-1)
    assert (served<=shock+1e-9).all()
    return cash,served,emergency,reg,np.array([0,build,build,.02,.02]),shock

def solve(env,signal):
    cash,service,ot,reg,fees,shock=env
    seen={'none':np.zeros_like(cash),'served':service,'cash':cash,
          'flag':(ot.sum(-1)>1e-9).astype(float),
          'site':(ot[...,0]>1e-9)+2*(ot[...,1]>1e-9),
          'reveal':np.broadcast_to(np.arange(4)[:,None,None,None],cash.shape)}[signal]
    eq=np.isclose(seen[:,None],seen[None,:],rtol=0,atol=1e-9)
    compatible=np.einsum('pqkur,q->pkur',eq,bits)
    # Every possible next observation partitions the current posterior support.
    child=compatible[None,...]&np.arange(16)[:,None,None,None,None]
    kidx=nextk.clip(min=0)[None,None,:,:,None]
    ridx=np.arange(3)
    val=np.zeros((3,16,6,3));policies=[]
    for h in range(H-1,-1,-1):
        following=val[:,child,kidx,ridx]
        outcome=np.einsum('mp,zmpkur->zmkur',weights,following+cash[None,None])
        q=-fees+g*np.einsum('zrs,zmkus->zmkru',P,outcome)
        q=np.where(ok[None,None,:,None,:],q,-np.inf)
        policies.append(q.argmax(-1))
        val=q.max(-1)
    return val[:,:,0,2],policies[::-1],compatible

def forward(env,pol,obs):
    # Independent evaluation of the chosen actions via forward probability mass.
    cash,service,ot,reg,fees,shock=env
    rows=[]
    for j in range(3):
        for c in range(4):
            states={(15,0,2):1.}
            total=0.;treated=0.;mass=0.
            for t in range(H):
                new={}
                for (m,k,r),prob in states.items():
                    u=pol[t][j,m,k,r]
                    assert ok[k,u] and (m&bits[c])
                    total-=prob*g**t*fees[u]
                    for rn,pr in enumerate(P[j,r]):
                        p=prob*pr
                        total+=p*g**(t+1)*cash[c,k,u,rn]
                        treated+=p*g**(t+1)*service[c,k,u,rn]
                        mass+=p*g**(t+1)*shock[rn]
                        state=(m&obs[c,k,u,rn],nextk[k,u],rn)
                        new[state]=new.get(state,0.)+p
                states=new
                assert abs(sum(new.values())-1)<1e-10
            rows.append([j,c,total,treated,mass])
    return np.array(rows)

def save(name,rows,cols,verify):
    x=pd.DataFrame(rows,columns=cols.split())
    file=D/'audit_value'/(name+'.csv')
    if verify:pd.testing.assert_frame_equal(x,pd.read_csv(file),atol=1e-9,rtol=1e-8,check_dtype=False)
    else:x.to_csv(file,index=False,float_format='%.13g')
    return x

def main(verify):
    (D/'audit_value').mkdir(exist_ok=True)
    refs=pd.read_csv(D/'information_oracle.csv')
    sensitivity=pd.read_csv(D/'closure_mdp_sensitivity.csv')
    paths=[];rows=[];mechanism=[]
    for market in ['US','NHS']:
        for dep,extra,build in product([.05,.10,.20],[.25,.34,.45],[.05,.08,.12]):
            base=(dep,extra,build)==(.1,.34,.08)
            env=setup(market,dep,extra,build)
            if base and market=='US':
                c,s,o,r,_,d=env
                for u in range(3):
                    reg=r[3,0,u,2].sum();ot=o[3,0,u,2].sum()
                    mechanism.append([u,d[2],reg,ot,d[2]-reg-ot,s[3,0,u,2],c[3,0,u,2]])
            for sig in ['none','flag','site','served','cash','reveal']:
                value,pol,obs=solve(env,sig)
                baseline=value[:,15];full=value[:,bits].mean(1)
                if sig=='none':
                    masked=baseline.copy();ceiling=full.copy()
                    if market=='US':
                        test=sensitivity[(sensitivity.deployable_spare_fraction==dep)&(sensitivity.overtime_cost==extra)&(sensitivity.expansion_cost==build)].sort_values('context')
                        np.testing.assert_allclose(value[:,bits].T.flatten(),test.optimal_npv,atol=1e-8)
                np.testing.assert_allclose(full,ceiling,atol=1e-10)
                assert np.all(baseline>=masked-1e-9) and np.all(full>=baseline-1e-9)
                if base:
                    z=refs[refs.market==market]
                    np.testing.assert_allclose(value[:,bits].T.flatten(),z[z.policy=='full-information DP'].sort_values('context').npv,atol=1e-8)
                    np.testing.assert_allclose(masked,z[z.policy=='masked reactive DP'].groupby(z.context%3).npv.mean(),atol=1e-8)
                    outcomes=forward(env,pol,obs)
                    np.testing.assert_allclose(outcomes[:,2].reshape(3,4).mean(1),baseline,atol=1e-8)
                    for j,c,t,y,l in outcomes:paths.append([market,sig,rhos[int(j)],int(c),int(pol[0][int(j),15,0,2]),t,y,l])
                # Alone, A splits {0,1} vs {2,3}; B splits {0,2} vs {1,3}.
                a=value[:,[3,12]].mean(1);b=value[:,[5,10]].mean(1)
                hh=.75*value[:,7]+.25*value[:,8]
                for j,rho in enumerate(rhos):
                    rows.append([market,dep,extra,build,rho,sig,masked[j],baseline[j],a[j],b[j],hh[j],full[j]])
    z=save('timing',rows,'market deploy extra build rho feedback blind history A B both_tight full',verify)
    save('forward',paths,'market feedback rho profile first_action npv served demand',verify)
    print(save('mechanism',mechanism,'action demand regular emergency unmet served contribution',verify))
    p=z.query('deploy==0.1 and extra==0.34 and build==0.08').groupby(['market','feedback'])[['blind','history','A','B','both_tight','full']].mean()
    print(p.round(7).to_string())
    print(100*p.sub(p.blind,axis=0).div(p.full-p.blind,axis=0).round(4))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)

