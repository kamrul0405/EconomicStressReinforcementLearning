"""Who benefits? Compare network totals with individual pooled-area bills.
Post hoc analysis; the economic unit is an administrative group, not a person."""
from feed_eval import write,D,np,pd,argparse
def main(verify):
    z=pd.read_csv(D/'ledgers.csv')
    w=z[z.policy=='fresh'].query('seed==21').groupby(['service','lead','cap','region'],as_index=False).units.sum()
    z=pd.read_csv(D/'by_region.csv').merge(w,validate='one_to_one')
    rows=[]
    for key,g in z.groupby(['service','lead','cap']):
        g=g.sort_values('units')
        for policy in ['stale','rule']:
            for label,f in [('all',g),('small',g[:len(g)//2]),('large',g[len(g)//2:])]:
                gain=f[policy]-f.fresh
                pct=gain/f[policy]
                gross=gain.clip(lower=0).sum()
                cost=(-gain).clip(lower=0).sum()
                assert np.isclose(gross-cost,gain.sum())
                rows.append([*key,policy,label,len(f),(gain>0).sum(),100*gain.sum()/f[policy].sum(),100*pct.median(),gross,cost,
                   100*cost/gross if gross>0 else None,100*cost/f[policy].sum()])
    d=pd.DataFrame(rows,columns='service lead cap versus size regions better aggregate typical gross_gain gross_loss compensation_pct baseline_pct'.split())
    write(d,'incidence',verify)
    print(d.query('lead==1 and cap==1 and size=="all"').round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)