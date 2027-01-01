"""Common reporting cut-off: no training outcome later than February 2025.
Test one further month of staleness, then two, with one-month delivery throughout."""
from feed_eval import *
from feed_summary import costs
def run(verify):
    rows=[];groups=[]
    for name in ['MRI','CT']:
        for i in range(8):
            e=panel(name,i,False,True)
            a=panel(name,i,True,True)
            assert a['meta'].origin.max()=='2024-09'
            assert not set(a['meta'].provider)&set(e['meta'].provider)
            assert not set(a['meta'].parent)&set(e['meta'].parent)
            check_e=panel(name,i,False)
            for j,y in [(0,0),(2,1)]:np.testing.assert_allclose(e['x'][j],check_e['x'][y])
            w=dict(np.load(D/'latency'/f'{name}_1_{i}'/'ppo_3600.npz'))
            meta=e['meta'].drop_duplicates(['origin','parent'])
            for k in range(3):
                acts=nn(e,w,1,k,k)
                for seed,act in zip(SEEDS,acts):
                    v=components(e,act,1,1)[:,0]
                    check(e,act,1,0,1,v)
                    for r,payment in zip(meta.itertuples(),v):rows.append([name,i,k,seed,r.parent,r.origin,payment])
    z=pd.DataFrame(rows,columns='service fold lag seed region period paid'.split())
    write(z,'latency_replay',verify)
    for name,h in z.groupby('service'):
        p=h.groupby(['lag','region','seed'],as_index=False).paid.sum()
        c={k:costs(v) for k,v in p.groupby('lag')}
        for a,b in [(0,1),(1,2),(0,2)]:
            rng=np.random.default_rng(3097);n=len(c[a])
            w=rng.multinomial(n,np.ones(n)/n,10000);s=rng.multinomial(6,np.ones(6)/6,10000)
            x,y=c[a],c[b]
            lo,hi=np.quantile(100*(1-((w@x)*s).sum(1)/((w@y)*s).sum(1)),[.025,.975])
            groups.append([name,a,b,100*(1-x.sum()/y.sum()),lo,hi,int((x.mean(1)<y.mean(1)).sum()),n])
    g=pd.DataFrame(groups,columns='service fresh stale saved low high wins regions'.split())
    print(g.round(3).to_string(index=False));write(g,'latency_summary',verify)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)