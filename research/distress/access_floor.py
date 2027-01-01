"""Optimise the value of earlier information at matched service, in model units.

Run in research/distress. The LP optimises Markov action probabilities, not
randomised *disclosure*: a single report package applies to all 12 contexts.
"""
from argparse import ArgumentParser
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack, csr_matrix
from audit_information import D, g, H, P, rhos, nextk, ok, setup, solve, bits
from audit_ppo import seeds, mapping
from advance_report import map_first

OUT = D / 'access_floor'
ARMS = ('late', 'A', 'B', 'full')
N = 12
# Context c = 3 * true profile + persistence index. All start at k=0, r=2.
C, T, K, R, U = np.where(np.broadcast_to(ok[None,None,:,None,:], (N,H,6,3,5)))
J = np.arange(len(C))
def state(c,t,k,r):
    return ((c*H+t)*6+k)*3+r

def dynamics():
    """Undiscounted mass in each reachable state equals incoming probability."""
    idx = T < H-1
    rows, cols, vals = [state(C,T,K,R)], [J], [np.ones(len(J))]
    for rn in range(3):
        rows.append(state(C[idx], T[idx]+1, nextk[K[idx],U[idx]], rn))
        cols.append(J[idx])
        vals.append(-P[C[idx]%3,R[idx],rn])
    mat = coo_matrix((np.hstack(vals),(np.hstack(rows),np.hstack(cols))),
                     shape=(N*H*18,len(J))).tocsr()
    rhs = np.zeros(mat.shape[0])
    rhs[state(np.arange(N),0,0,2)] = 1.
    return mat, rhs
MASS, INITIAL = dynamics()

def observations(arm):
    # At time zero contexts sharing a visible state must have identical actions.
    # At every subsequent decision both profiles have been disclosed.
    alias = {'late':[0,0,0,0], 'A':[0,0,2,2], 'B':[0,1,0,1],
             'full':[0,1,2,3]}[arm]
    idx = J[(T==0)&(K==0)&(R==2)].reshape(N,5)
    rows = []
    for c in range(N):
        other = 3*alias[c//3]+c%3
        if c != other:
            rows.extend(zip(idx[c],idx[other]))
    if not rows:
        return MASS, INITIAL
    mat = coo_matrix((np.tile([1.,-1.],len(rows)),
                      (np.repeat(np.arange(len(rows)),2),np.ravel(rows))),
                     shape=(len(rows),len(J)))
    return vstack([MASS,mat],format='csr'), np.r_[INITIAL,np.zeros(len(rows))]
EQUAL = {arm:observations(arm) for arm in ARMS}

def accounting(env):
    cash, served, _, _, fees, shock = env
    prob = P[C%3,R]
    gross = np.sum(prob*cash[C//3,K,U],axis=1)
    value = g**T*(g*gross-fees[U])
    flow = g**(T+1)*np.sum(prob*served[C//3,K,U],axis=1)
    load = g**(T+1)*(prob@shock)
    period = csr_matrix((flow,(C*H+T,J)),shape=(N*H,len(J)))
    context = csr_matrix((flow,(C,J)),shape=(N,len(J)))
    demand = csr_matrix((load,(C,J)),shape=(N,len(J)))
    return value, {'pooled':csr_matrix(flow.reshape(1,-1)),
                   'context':context, 'annual':period}, demand

def propagate(policy):
    """Independent forward replay. A policy must have shape [t,c,k,r,action]."""
    x = np.zeros(len(J))
    p = np.zeros((N,6,3))
    p[:,0,2] = 1.
    for t in range(H):
        step = T==t
        c,k,r,u = C[step],K[step],R[step],U[step]
        x[step] = p[c,k,r] * policy[t,c,k,r,u]
        p.fill(0.)
        for s in range(3):
            np.add.at(p,(c,nextk[k,u],s),x[step]*P[c%3,r,s])
        np.testing.assert_allclose(p.sum((1,2)),1,atol=2e-9,rtol=0)
    return x

def planner(env,arm):
    """Cash-only comparison with deterministic DP tie breaking (lowest index)."""
    _,pol,_ = solve(env,'reveal')
    masks = {'late':[15]*4, 'A':[3,3,12,12], 'B':[5,10,5,10],
             'full':bits}
    policy = np.empty((H,N,6,3),dtype=int)
    for c in range(N):
        for t in range(H):
            m = bits[c//3] if t>0 else masks[arm][c//3]
            policy[t,c] = pol[t][c%3,m]
    return propagate(np.eye(5)[policy])

def optimise(arm,value,B,baseline):
    eq,target = EQUAL[arm]
    a = -B if B is not None else None
    b = a@baseline if B is not None else None
    sol = linprog(-value,A_eq=eq,b_eq=target,A_ub=a,b_ub=b,method='highs',
                  options={'primal_feasibility_tolerance':1e-10,
                           'dual_feasibility_tolerance':1e-10})
    assert sol.success, sol.message
    x = sol.x
    # Certificate from equality and inequality multipliers and reduced costs.
    price = sol.eqlin.marginals
    dual = target@price
    slack = -value-eq.T@price
    if B is not None:
        mult = sol.ineqlin.marginals
        assert mult.max()<1e-8 and (B@(x-baseline)).min()>-1e-8
        slack -= a.T@mult
        dual += b@mult
    assert slack.min()>-1e-8 and abs(dual+value@x)<1e-8
    # Recover policy probabilities and replay independently of the mass equations.
    policy = np.zeros((H,N,6,3,5))
    policy[T,C,K,R,U] = np.maximum(x,0.)
    den = policy.sum(-1)
    policy[den==0,0] = 1.
    policy /= policy.sum(-1, keepdims=True)
    replay = propagate(policy)
    np.testing.assert_allclose(replay,x,atol=3e-9,rtol=0)
    np.testing.assert_allclose(eq@replay,target,atol=3e-9,rtol=0)
    mixed = (np.sum(policy>1e-7,axis=-1)>1)&(den>1e-8)
    return replay,int(mixed.sum())

def metrics(value,limits,demand,flow,base):
    load = demand@flow
    np.testing.assert_allclose(load,demand@base,rtol=0,atol=1e-8)
    vol = limits['context']@flow
    delta = (vol-limits['context']@base)/load
    return dict(npv=value@flow/N, service=vol.sum()/load.sum(),
                worst_pp=100*delta.min(), cases_down=int((delta< -1e-8).sum()),
                years_down=int(((limits['annual']@(flow-base)) < -1e-8).sum()))

def run(market,deploy=.1,extra=.34,build=.08):
    env = setup(market,deploy,extra,build)
    value,limits,demand = accounting(env)
    baseline = planner(env,'late')
    rows = []
    for arm in ARMS:
        exact = planner(env,arm)
        for floor in ('none',*limits):
            x,mix = optimise(arm,value,limits.get(floor),baseline)
            if floor=='none':
                np.testing.assert_allclose(value@exact,value@x,rtol=0,atol=1e-8)
                x = exact
                mix = 0
            rows.append(dict(market=market,deploy=deploy,extra=extra,build=build,
                             arm=arm,floor=floor,mixed=mix,
                             **metrics(value,limits,demand,x,baseline)))
    return pd.DataFrame(rows)

def grid():
    reference = pd.read_csv(D/'advance/exact.csv')
    tables = []
    for z in reference.itertuples(index=False):
        # In the English calibration even gross demand fits the overflow cap at
        # either receiving site. All cash policies serve all demand; no LP grid
        # is needed beyond confirming this identity in the reference case.
        if z.market!='US' and (z.deploy,z.extra,z.build)!=(.1,.34,.08):
            assert setup(z.market,z.deploy,z.extra,z.build)[-1].max()<=.12
            continue
        part = run(z.market,z.deploy,z.extra,z.build)
        q = part.pivot(index='floor',columns='arm',values='npv').loc[
            ['none','pooled','context','annual'],list(ARMS)]
        np.testing.assert_allclose(q.loc['none'],[z.history,z.A,z.B,z.full],atol=1e-9,rtol=0)
        assert (q.diff().iloc[1:].values<1e-8).all()
        for name in ['A','B']:
            assert (q[name]>=q.late-1e-8).all() and (q[name]<=q.full+1e-8).all()
        assert (part.query("floor=='context'").cases_down==0).all()
        assert (part.query("floor=='annual'").years_down==0).all()
        tables.append(part)
    return pd.concat(tables,ignore_index=True)

def frozen(arm,seed):
    if arm=='late':
        path,idx=D/'audit_value'/f'late_{seed}.npz',mapping('late')
    elif arm=='full':
        path,idx=D/f'closure_ppo_{seed}_0.npz',np.arange(1296)
    else:
        path,idx=D/'advance'/f'early_{arm}_{seed}.npz', map_first(arm)
    with np.load(path) as z:
        pol=z['policy']
        np.testing.assert_array_equal(pol.ravel(),pol.ravel()[idx])
        valid_logits=np.where(ok[(idx//3)%6],z['logits'][idx],-np.inf)
        np.testing.assert_array_equal(valid_logits.argmax(1),pol.ravel())
        return np.eye(5)[pol],idx.reshape(H,N,6,3)[0,:,0,2]

def stress():
    # Historical 64-scenario grid from economic_uncertainty.py. No GPU imports.
    cases=list(product([.04,.075,.15,.25],[.21,.29,.40,.52],[.04,.065,.10,.15]))
    return [(a,b,c,*accounting(setup('US',a,b,c))) for a,b,c in cases]

def guard():
    """Use the early policy only when every compatible context meets its floor."""
    value,limits,demand=accounting(setup('US',.1,.34,.08))
    ref=pd.read_csv(D/'advance/replay.csv')
    rows=[]
    transport=[]
    cases=stress()
    quotes={b:accounting(setup('US',.1,.34,b))[0] for b in {z[2] for z in cases}}
    for seed in seeds:
        late,_=frozen('late',seed)
        base=propagate(late)
        for arm in ARMS:
            pol,observed=frozen(arm,seed)
            x=propagate(pol)
            old=ref[(ref.arm==arm)&(ref.seed==seed)].sort_values('context')
            raw=np.bincount(C,weights=value*x)
            np.testing.assert_allclose(np.c_[raw,limits['context']@x,demand@x],
                                       old[['npv','served','demand']],atol=1e-9,rtol=0)
            gain=raw-np.bincount(C,weights=value*base)
            diff=limits['context']@(x-base)
            use=np.zeros(N,dtype=bool)
            for signal in np.unique(observed):
                mask=observed==signal
                use[mask]=diff[mask].min()>=-1e-9 and gain[mask].mean()>1e-9
            guarded=np.where(use[None,:,None,None,None],pol,late)
            y=propagate(guarded)
            np.testing.assert_allclose(y,np.where(use[C],x,base),atol=1e-9,rtol=0)
            eq,rhs=EQUAL[arm]
            np.testing.assert_allclose(eq@y,rhs,atol=1e-9,rtol=0)
            for label,flow in [('raw',x),('guarded',y)]:
                m=metrics(value,limits,demand,flow,base)
                if label=='guarded':
                    assert m['cases_down']==0 and m['npv']>=value@base/N-1e-9
                rows.append(dict(seed=seed,arm=arm,policy=label,
                                 uses_early=int(use.sum()) if label=='guarded' else (0 if arm=='late' else N),
                                 gain=m['npv']-value@base/N,**m))
            if arm=='B':
                # Change only the price used for screening. Policies, occupancy
                # calibration, risk and emergency prices retain nominal values.
                screened={}
                placebo={}
                for b,quote in quotes.items():
                    delta=np.bincount(C,weights=quote*(x-base))
                    take=np.zeros(N,dtype=bool)
                    for signal in np.unique(observed):
                        mask=observed==signal
                        take[mask]=diff[mask].min()>=-1e-9 and delta[mask].mean()>1e-9
                    active=np.where(take[None,:,None,None,None],pol,late)
                    screened[b]=propagate(active)
                    # A fair independent B label, not the true B signal. Keep
                    # the selected branch for all six years. From year two use
                    # the true profile in that branch, not the fake report.
                    fake=[]
                    for report in [0,1]:
                        obs=3*report+np.arange(N)%3
                        branch=np.where(take[obs][None,:,None,None,None],pol,late)
                        branch[0]=active[0,obs]
                        fake.append(propagate(branch))
                    placebo[b]=np.mean(fake,axis=0)
                    e,t=EQUAL['late']
                    np.testing.assert_allclose(e@placebo[b],t,rtol=0,atol=1e-9)
                for dep,extra,build,v,L,d in cases:
                    for label,test in [('frozen',y),('quote',screened[build]),('sham',placebo[build])]:
                        m=metrics(v,L,d,test,base)
                        transport.append(dict(seed=seed,guard=label,deploy=dep,extra=extra,
                                              build=build,gain=m['npv']-v@base/N,**m))
    return pd.DataFrame(rows),pd.DataFrame(transport)

def fees(data):
    vals=data.pivot(index=['market','deploy','extra','build','floor'],
                    columns='arm',values='npv').reset_index()
    high=vals[['A','B']].max(axis=1)
    vals['best_single']=np.where(abs(vals.A-vals.B)<1e-9,'tie',np.where(vals.A>vals.B,'A','B'))
    vals['lower']=vals.full-high
    vals['upper']=high-vals.late
    vals['width']=(vals.upper-vals.lower).clip(lower=0.)
    vals['choice_0015']=(vals[list(ARMS)]-np.array([0,.0015,.0015,.003])).round(10).idxmax(axis=1)
    return vals.rename_axis(None,axis=1)

def summary(frontier,ppo,transport):
    table=fees(frontier)
    print(table.query("market=='US' and deploy==.1 and extra==.34 and build==.08").to_string(index=False))
    print(ppo.groupby(['arm','policy'])[['npv','service','gain','cases_down']].mean())
    by=transport.groupby(['guard','deploy','extra','build']).gain.mean()
    print(by.groupby('guard').agg(['mean','min','max']))
    print('Positive mean gains:',(by>1e-9).groupby('guard').sum())
    print('Any context losses by seed and setting:',
          (transport.cases_down>0).groupby(transport.guard).sum())
    print('True vs sham', (by.unstack('guard').quote-by.unstack('guard').sham).describe())

def main(verify):
    OUT.mkdir(exist_ok=True)
    frontier=grid()
    ppo,transport=guard()
    tables={'frontier':frontier,'fees':fees(frontier),'ppo':ppo,'stress':transport}
    for name,df in tables.items():
        path=OUT/(name+'.csv')
        if verify:
            # Alternative optimal LP policies can differ across solver releases.
            # Compare the optimum, not solver-specific choices on tied faces.
            cols=list(df.columns) if name!='frontier' else list(df.columns[:6])+['npv']
            pd.testing.assert_frame_equal(pd.read_csv(path)[cols],df[cols],rtol=1e-8,
                                          atol=1e-8,check_dtype=False)
        else:
            df.to_csv(path,index=False,float_format='%.13g')
    summary(frontier,ppo,transport)
    print('Verified' if verify else 'Wrote',len(tables),'tables.')

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)

