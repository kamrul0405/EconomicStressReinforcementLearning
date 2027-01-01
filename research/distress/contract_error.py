"""Secondary within-network audit: remove training instability and match relative errors."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from contract_eval import *
def evaluate(name):
    e=cohort(name)
    W=dict(np.load(D/'ppo_3600.npz'))
    records=[]
    for cap in CAP:
        bids={'true':test,'midpoint':test*0}
        for j,label in enumerate(['rent','commit','emergency']):
            for sign in [-1,1]:
                r=test.copy()
                r[:,j]+=sign*.05*(test[:,j]+[4,4,2][j])
                assert np.abs(r).max()<=1
                bids[label+('_low' if sign<0 else '_high')]=r
        for seed,j in zip(SEEDS,range(12,18)):
            for label,terms in bids.items():
                aa=predict(e,cap,W,j,terms[:1] if label=='midpoint' else terms)
                fees=components(e,aa,cap)
                paid=charge(fees)
                roll=paid.sum(0)
                if label=='true': reference=aa
                change=(aa[:,:,0]!=reference[:,:,0]).mean()
                for p,cost0 in zip(e['meta'].groupby(['origin','parent'],sort=False).size().index.get_level_values(1),roll):
                    records.append([name,cap,label,seed,p,cost0,change])
    print(name,flush=True)
    return pd.DataFrame(records,columns=['test','cap','label','seed','parent','cost','switch'])
def main(verify):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        z=pd.concat(pool.map(evaluate,MODES),ignore_index=True)
    full=pd.read_csv(D/'by_seed.csv')
    for key,d in z.query("label=='true'").groupby(['test','seed']):
        mode,s=key
        np.testing.assert_allclose(d.cost.sum(),full.query("test==@mode and seed==@s and policy=='both'").cost.item(),rtol=1e-8)
    rows=[]
    for name,d in z.groupby('test'):
        v=d.groupby(['label','parent','seed']).cost.sum()
        A=v.loc['true'].unstack().to_numpy()
        n=len(A)
        rng=np.random.default_rng(335)
        G=rng.multinomial(n,np.ones(n)/n,size=5000)
        S=rng.multinomial(6,np.ones(6)/6,size=5000)
        mix=lambda x:((G@x)*S).sum(1)
        for label in ['midpoint','rent','commit','emergency']:
            get=lambda x:v.loc[x].unstack().to_numpy()
            L,H=(get(label),get(label)) if label=='midpoint' else (get(label+'_low'),get(label+'_high'))
            avg=(L+H)*.5
            change=d[d.label.str.startswith(label)].groupby(['cap','label','seed']).switch.first().mean()
            rows.append([name,label,100*(avg.sum()/A.sum()-1),100*(L.sum()/A.sum()-1),100*(H.sum()/A.sum()-1),100*change,
                     *np.quantile(100*(mix(avg)/mix(A)-1),[.025,.975])])
    out=pd.DataFrame(rows,columns='test term avg_pct low_pct high_pct switched_pct lo hi'.split())
    save('local_errors',out,verify)
    print(out.round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
