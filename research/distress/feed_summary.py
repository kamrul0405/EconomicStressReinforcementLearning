"""Blind scoring by geography; clustered, paired, service-specific intervals."""
from feed_eval import *
import json
def costs(df):
    h=df.pivot(index='region',columns='seed',values='paid')
    assert not h.isna().any().any()
    return np.broadcast_to(h.values,(len(h),6))
def analyse(d):
    rows=[];rob=[];maprows=[];periods=[]
    for (m,lead,cap),f in d.groupby(['service','lead','cap']):
        rng=np.random.default_rng(1925)
        regions=f.region.nunique()
        draws=rng.multinomial(regions,np.full(regions,1/regions),10000)
        seeds=rng.multinomial(6,np.ones(6)/6,10000)
        p=f.groupby(['policy','region','seed'],as_index=False).paid.sum()
        v={k:costs(z) for k,z in p.groupby('policy')}
        for target,ref in [('fresh',r) for r in v if r!='fresh']+[('stale','unadapted'),('rule_fresh','rule_stale'),('rule_fresh','stale'),('stale','rule_stale'),('queue','rule_queue')]:
            x,y=v[target],v[ref]
            diff=100*(1-x.sum()/y.sum())
            by_seed=100*(1-x.sum(0)/y.sum(0))
            by_area=100*(1-x.mean(1)/y.mean(1))
            loo=100*(1-(x.sum()-x.sum(1))/(y.sum()-y.sum(1)))
            sample=lambda a:np.sum((draws@a)*seeds,axis=1)
            ci=np.quantile(100*(1-sample(x)/sample(y)),[.025,.975])
            rows.append([m,lead,cap,target,ref,diff,*ci,regions,(by_area>0).sum(),np.median(by_area),by_seed.min(),by_seed.max(),loo.min(),loo.max(),x.sum()/6,y.sum()/6])
        group=f.groupby(['policy','region','period'],as_index=False)[['paid','rental','commitments','spot','overflow']].mean()
        for period,g in group.groupby('period'):
            sums=g.groupby('policy').paid.sum()
            periods.append([m,lead,cap,period,*(100*(1-sums.fresh/sums[k]) for k in ['stale','rule_fresh','unadapted','queue'])])
        for region,g in group.groupby('region'):
            sums=g.groupby('policy').paid.sum()
            maprows.append([m,lead,cap,region,sums.fresh,sums.stale,sums.rule_fresh,sums.queue])
        comps=group.groupby('policy')[['rental','commitments','spot','overflow']].sum()
        # No refitting or ex-post selection: frozen actions repriced.
        for r,b,s in product([.45,.60,.75],[1.8,2.4,3.0],[0,1,2]):
            bill=comps@np.array([r,b,1,s])
            rob.append([m,lead,cap,r,b,s,*(100*(1-bill.fresh/bill[k]) for k in ['stale','rule_fresh','unadapted','queue'])])
    return [pd.DataFrame(data,columns=cols.split()) for data,cols in [
        (rows,'service lead cap arm ref saving low high regions wins median minseed maxseed minloo maxloo cost baseline'),
        (rob,'service lead cap rental buy premium vs_stale vs_rule vs_mismatch vs_queue'),
        (maprows,'service lead cap region fresh stale rule queue'),
        (periods,'service lead cap period vs_stale vs_rule vs_mismatch vs_queue')]]
def run(verify):
    d=pd.read_csv(D/'ledgers.csv')
    runs=[json.loads(j.read_text()) for j in D.glob('*_*/run.json')]
    assert len(runs)==32 and all(z['updates']==3600 and z['seeds']==SEEDS for z in runs)
    assert len(set((z['modality'],z['fold'],z['lead']) for z in runs))==32
    print('active decisions',sum(sum(z['active_decisions']) for z in runs),'site-months',sum(z['replayed_site_months'] for z in runs))
    np.testing.assert_allclose(d.paid,d.rental*.6+d.commitments*2.4+d.spot+d.overflow,atol=1e-6)
    a,b,c,e=analyse(d)
    for t,z in zip(['comparisons','reprice','by_region','by_period'],[a,b,c,e]):write(z,t,verify)
    print(a.query("cap==1 and lead==1 and arm=='fresh'").round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');run(p.parse_args().verify)