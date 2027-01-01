"""CPU replay of all training budgets under identical cash and capacity assumptions."""
from scarcity_env import *
from diagnostic_policy import estimate
import argparse

def naive(e,buy,rent):
    return np.where(e['use'][:,:1]>=buy,2,np.where(e['use']>=rent,1,0))

def choose(e,cap):
    grid=np.arange(12)/10
    return min((cost(e,naive(e,b,r),cap)[0].sum(),b,r) for b in grid for r in grid)[1:]

def tabular(train,e):
    x=np.vstack([train['d'],e['d']]).clip(max=1)
    cuts=np.quantile(train['use'],[.25,.5,.75])
    states=np.searchsorted(cuts,np.vstack([train['use'],e['use']]),side='right')
    tr=np.arange(len(x))<len(train['d'])
    return estimate(x,states,tr,.60,2.40)[~tr]

def models(env,cap,update):
    with np.load(O/f'ppo_{update}.npz') as w:
        for j,name in enumerate(ARMS):
            for i,seed in enumerate(SEEDS):
                z={k:w[k][j*len(SEEDS)+i] for k in ['W','b','A','c']}
                yield name,seed,policy(env,cap if name=='informed' else 1,z)

def assess(e,raw,cap):
    paid,gap,bought=cost(e,raw,cap)
    # Check first group via separate month-by-month accounting, no action matrix.
    idx=np.flatnonzero(e['id']==0)
    w=e['w'][idx]
    owned=np.zeros(len(idx),bool)
    total=0.;emergency=0.
    for t in range(6):
        u=raw[idx,t]
        total+=w@np.where(owned,0,np.choose(u,[0,.6,2.4]))
        owned|=(u==2)
        need=w@np.maximum(0,e['d'][idx,t]-(owned|(u==1)).astype(float))
        spill=max(0,need-w.sum()*cap)
        total+=need+spill;emergency+=spill
    np.testing.assert_allclose([total,emergency],[paid[0],gap[0]],atol=1e-7)
    return paid,gap,bought

def record(file,table,verify):
    path=O/(file+'.csv')
    if verify:
        pd.testing.assert_frame_equal(pd.read_csv(path),table.reset_index(drop=True),atol=1e-7,rtol=1e-8,check_dtype=False)
    else: table.to_csv(path,index=False,float_format='%.12g')

def main(verify,mode):
    global O,CHECK
    services=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY']
    if mode!='pilot':
        O=O/mode
        CHECK=[*CHECK,3600]
        services+=['COLONOSCOPY','GASTROSCOPY']
    train=cohort(fit=True)
    thresholds={c:choose(train,c) for c in CAP}
    print('Thresholds',thresholds)
    record('thresholds',pd.DataFrame([[c,*v] for c,v in thresholds.items()],columns=['cap','buy','rent']),verify)
    rows=[]; group=[]; scores=[]
    for name in services:
        e=cohort(name)
        meta=e['meta'].groupby(['origin','parent'],sort=False).size().reset_index(name='sites')
        assert np.all(e['id']==e['meta'].groupby(['origin','parent'],sort=False).ngroup())
        X=e['use']
        load=(e['d']*e['w'][:,None]).sum()
        f=tabular(train,e)
        for cap in CAP:
            fixed=dict(wait=np.zeros_like(X,int),buy=np.full_like(X,2,int),rent=np.ones_like(X,int),
                    simple=np.where(X*np.arange(6,0,-1)>2.4,2,0),threshold=naive(e,*thresholds[cap]),fitted_Q=f)
            z=[(rule,0,CHECK[-1],act) for rule,act in fixed.items()]
            for it in CHECK:
                z.extend([(label,seed,it,act) for label,seed,act in models(e,cap,it)])
            for label,seed,it,act in z:
                paid,gap,bought=assess(e,act,cap)
                rows.append([name,cap,label,seed,it,len(X),len(meta),paid.sum(),gap.sum(),100*gap.sum()/load,100*bought.sum()/e['w'].sum()])
                if it==CHECK[-1]:
                    for h,(origin,parent,n) in enumerate(meta.itertuples(index=False,name=None)):
                        group.append([name,cap,label,seed,origin,parent,n,paid[h],gap[h]])
    cols='test cap rule seed updates windows groups cost emergency emergency_pct buy_pct'.split()
    d=pd.DataFrame(rows,columns=cols)
    groups=pd.DataFrame(group,columns='test cap rule seed origin parent n cost emergency'.split())
    t=groups.groupby(['test','parent','rule']).cost.sum().unstack('rule')
    t[ARMS]=t[ARMS]/len(SEEDS)
    comps=[]
    for name,v in t.groupby(level=0):
        n=len(v)
        pick=np.random.default_rng(101).integers(0,n,(5000,n))
        for base in ['ordinary','masked','buy','simple','threshold','fitted_Q','wait','rent']:
            a,b=v[base].to_numpy(),v.informed.to_numpy()
            deltas=100*(1-b[pick].sum(1)/a[pick].sum(1))
            loo=100*(1-(b.sum()-b)/(a.sum()-a))
            w=d[(d.test==name)&(d.updates==CHECK[-1])].groupby(['rule','seed']).cost.sum()
            h=w.loc[base].values
            wins=int((w.loc['informed'].values<h-1e-6).sum())
            comps.append([name,base,n,100*(1-b.sum()/a.sum()),*np.quantile(deltas,[.025,.975]),loo.min(),loo.max(),wins])
    comp=pd.DataFrame(comps,columns='test comparator parents saving_pct lo hi omit_min omit_max seed_wins'.split())
    summary=d.groupby(['test','cap','rule','updates'],as_index=False)[['cost','emergency_pct','buy_pct']].mean()
    b=summary.query("rule=='buy'")[['test','cap','cost']].rename(columns={'cost':'buy_cost'})
    summary=summary.merge(b,on=['test','cap'])
    summary['saving_pct']=100*(1-summary.cost/summary.buy_cost)
    for name,frame in [('scores',d),('by_group',groups),('summary',summary),('comparisons',comp)]:
        record(name,frame,verify)
    print(comp.round(3).to_string(index=False))
    print('CPU evaluation complete:',mode)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    parser.add_argument('--mode',choices=['pilot','constant','anneal'],default='pilot')
    args=parser.parse_args()
    main(args.verify,args.mode)
