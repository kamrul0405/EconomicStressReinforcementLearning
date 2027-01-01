"""Two-by-two attribution on the SAME bill; no addition of unequal-base percentages.
Post hoc: equally weight the two possible orders of improving the feed and policy."""
from feed_eval import D,pd,np,write,argparse
from feed_summary import costs
def run(verify):
    d=pd.read_csv(D/'ledgers.csv')
    rows=[]
    for (s,l,c),g in d.groupby(['service','lead','cap']):
        f=g.groupby(['policy','region','seed'],as_index=False).paid.sum()
        m={k:costs(v) for k,v in f.groupby('policy')}
        base=m['rule_stale'];upgrade=m['stale'];timely=m['rule_fresh'];both=m['fresh']
        info=.5*((base-timely)+(upgrade-both))
        algo=.5*((base-upgrade)+(timely-both))
        np.testing.assert_allclose(info+algo,base-both,atol=1e-8)
        np.testing.assert_allclose(info-algo,upgrade-timely,atol=1e-8)
        n=len(base)
        rng=np.random.default_rng(41662)
        w=rng.multinomial(n,np.ones(n)/n,10000);r=rng.multinomial(6,np.ones(6)/6,10000)
        total=lambda x:((w@x)*r).sum(1)
        for name,x in [('combined',base-both),('data',info),('algorithm',algo),('difference',info-algo),
                       ('timely_first',base-timely),('policy_first',base-upgrade),('interaction',timely+upgrade-base-both)]:
            low,high=np.quantile(100*total(x)/total(base),[.025,.975])
            rows.append([s,l,c,name,100*x.sum()/base.sum(),low,high,(x.mean(1)>0).sum(),n])
    f=pd.DataFrame(rows,columns='service lead cap effect points low high positive n'.split())
    write(f,'factorial',verify)
    print(f.query('lead==1 and cap==1').round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');run(p.parse_args().verify)