"""Reprice frozen actions and compare to robust, train-only policy search."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools,argparse
import numpy as np,pandas as pd
from scarcity_env import *
from scarcity_eval import naive
D=O/('contracts_taper' if __import__('os').environ.get('PPO_TAPER')=='1' else 'contracts')
MODES=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','COLONOSCOPY','GASTROSCOPY','DEXA_SCAN','FLEXI_SIGMOIDOSCOPY']
def grid(level):return np.array(list(itertools.product(level,repeat=3)))
train=grid([-1.,0.,1.])
test=grid([-.75,-.25,.25,.75])
rules=np.array(list(itertools.product(np.arange(12)/10,repeat=2)))
assert not set(map(tuple,train)) & set(map(tuple,test))
def price(x):
    return np.column_stack([.60+.15*x[:,0],2.4+.6*x[:,1],np.ones(len(x)),1+x[:,2]])
def components(e,raw,cap):
    # One cost ledger per policy, group-window and contract-independent cost component.
    z=raw==2
    a=np.where(np.cumsum(z,axis=2)>z.astype(int),3,raw)
    order=np.argsort(e['id'])
    start=np.r_[0,np.flatnonzero(np.diff(e['id'][order]))+1]
    def group(y):return np.add.reduceat(y[:,order],start,axis=1)
    w=e['w'][None,:,None]
    request=group(w*np.maximum(0,e['d'][None]-(a!=0)))
    return np.stack([group(w*(a==1)).sum(2),group(w*(a==2)).sum(2),request.sum(2),
                     np.maximum(0,request-cap*e['tot'][None,:,None]).sum(2)],axis=2)
def charge(c):
    return (c*price(test)[:,None,:]).sum(2)
def threshold(e,cap):
    arrays=np.stack([naive(e,*r) for r in rules])
    pieces=np.concatenate([components(e,arr,cap) for arr in np.array_split(arrays,12)])
    for j in (0,57,143):
        np.testing.assert_allclose(pieces[j]@price(np.zeros((1,3)))[0],cost(e,arrays[j],cap)[0],atol=1e-7)
    return pieces
def choose(e,cap):
    raw=threshold(e,cap).sum(1)
    training=raw@price(train).T
    regret=training/training.min(0)-1
    robust=int(regret.max(1).argmin())
    tuned=(raw@price(test).T).argmin(0)
    return robust,tuned,regret.max(1)[robust]
def predict(e,cap,W,j,x):
    a=e['x'].reshape(-1,5)
    b=np.column_stack([np.full(len(x),2*(cap-1)),x])
    hidden=np.tanh((a@W['W'][j,:5]+W['b'][j])[None]+(b@W['W'][j,5:])[:,None])
    return (hidden@W['A'][j]+W['c'][j]).argmax(-1).reshape(len(x),len(e['w']),6)

def run(name,choice):
    e=cohort(name)
    pp=e['meta'].groupby(['origin','parent'],sort=False).size().reset_index()
    assert (e['id']==e['meta'].groupby(['origin','parent'],sort=False).ngroup()).all()
    weights=lambda p:dict(np.load(p/'ppo_3600.npz'))
    W=weights(D);old=weights(O/'anneal')
    ids={tuple(k):i for i,k in enumerate(test)}
    ledger=[];totals=[]
    for cap in CAP:
        rb,opt,_=choice[cap]
        th=threshold(e,cap)
        plans={'robust':charge(th[rb:rb+1]),'tuned':charge(th[opt]),'buy':charge(th[:1])}
        # All policies pay identical true prices. Only their observations differ.
        for seed_i,seed in enumerate(SEEDS):
            values=plans.copy()
            j=12+seed_i
            informed=components(e,predict(e,cap,W,j,test),cap)
            values['both']=charge(informed)
            values['prices']=charge(components(e,predict(e,1,W,6+seed_i,test),cap))
            values['pool']=charge(components(e,predict(e,cap,W,seed_i,np.zeros((1,3))),cap))
            values['prior']=charge(components(e,predict(e,cap,old,j,np.empty((1,0))),cap))
            for axis,field in enumerate(['rent','commit','emergency','all']):
                y=test.copy()
                if axis==3:y*=-1
                else:y[:,axis]*=-1
                values['wrong_'+field]=charge(informed[[ids[tuple(k)] for k in y]])
                if axis!=3:
                    y[:,axis]=0
                    u,ii=np.unique(y,axis=0,return_inverse=True)
                    values['omit_'+field]=charge(components(e,predict(e,cap,W,j,u),cap)[ii.reshape(-1)])
            for label,x in values.items():
                assert x.shape==(64,len(pp)) and np.isfinite(x).all()
                for code,amt in zip(pp.parent,x.sum(0)):ledger.append([name,cap,label,seed,code,amt])
                totals.extend([[name,cap,label,seed,i,v] for i,v in enumerate(x.sum(1))])
    print(name,len(e['w']),flush=True)
    return ledger,totals,len(e['w'])

def save(file,v,verify):
    p=D/(file+'.csv')
    if verify:pd.testing.assert_frame_equal(v.reset_index(drop=True),pd.read_csv(p),check_dtype=False,atol=1e-6,rtol=1e-8)
    else:v.to_csv(p,index=False,float_format='%.12g')

def main(verify):
    fit=cohort(fit=True)
    choice={cap:choose(fit,cap) for cap in CAP}
    plan=[]
    for cap,(rb,opt,reg) in choice.items():
        plan.extend([[cap,i,*price(test)[i,[0,1]],price(test)[i,3]+1,*rules[r],*rules[rb],reg] for i,r in enumerate(opt)])
    save('term_grid',pd.DataFrame(plan,columns='cap scenario rental commitment premium buy_cut rent_cut robust_buy robust_rent training_max_regret'.split()),verify)
    rows=[];summary=[];data=[];seeds=[]
    for name in MODES:
        ledger,totals,n=run(name,choice)
        z=pd.DataFrame(ledger,columns='test cap policy seed parent cost'.split())
        v=pd.DataFrame(totals,columns='test cap policy seed scenario cost'.split())
        data.append(v.groupby(['test','scenario','cap','policy'],as_index=False).cost.mean())
        seeds.append(v.groupby(['test','seed','policy'],as_index=False).cost.sum())
        cross=z.groupby(['policy','parent','seed']).cost.sum()
        A=cross.loc['both'].unstack().to_numpy()
        rank=v.groupby(['cap','scenario','policy']).cost.mean().unstack()
        rng=np.random.default_rng(735)
        h=len(A)
        G=rng.multinomial(h,np.ones(h)/h,size=5000)
        S=rng.multinomial(6,np.ones(6)/6,size=5000)
        mix=lambda x:((G@x)*S).sum(1)
        for method in rank.columns:
            B=cross.loc[method].unstack().to_numpy()
            saving=100*(1-A.sum()/B.sum())
            delta=100*(B.sum()/A.sum()-1)
            q=100*(1-mix(A)/mix(B))
            assert np.isclose(B.sum(),rank[method].sum()*6)
            summary.append([name,n,method,saving,*np.quantile(q,[.025,.975]),delta,
                            int((B.sum(0)>A.sum(0)+1e-6).sum()),int((rank[method]>rank.both+1e-6).sum())])
        sums=rank.sum()
        threshold=(sums.pool-sums.both)/(sums.wrong_all-sums.both)
        rows.append([name,threshold,100*(1-sums.pool/sums.wrong_all),100*(1-sums.robust/sums.pool)])
    comp=pd.DataFrame(summary,columns='test windows comparator saving_pct lo hi premium_vs_both seed_wins case_wins'.split())
    crossings=pd.DataFrame(rows,columns='test wrong_fraction use_pool_if_wrong_pct robust_vs_pool_pct'.split())
    save('comparisons',comp,verify);save('crossings',crossings,verify)
    save('by_case',pd.concat(data,ignore_index=True),verify);save('by_seed',pd.concat(seeds,ignore_index=True),verify)
    print(comp.query("comparator in ['pool','tuned','prices','prior']").round(3).to_string(index=False))
    print(crossings.round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
