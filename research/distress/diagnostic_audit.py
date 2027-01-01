"""Post-plan controls: stale feeds, a static menu and unanticipated spot repricing."""
from diagnostic_policy import *

def costs(sample,lag,fitlag):
    m,a,q,tr,te,_=sample
    block,rent,buy=BASE
    demand,u,_=features(a,q,block,lag)
    _,first,_=features(a,q,block,fitlag)
    # Training histories use fitlag. Only test histories use lag.
    u[tr]=first[tr]
    cut=np.quantile(u[tr],[.25,.5,.75])
    s=np.searchsorted(cut,u,side='right')
    x=demand.clip(max=1)
    p=estimate(x,s,tr,rent,buy)
    gross,actions=replay(p,x,rent,buy)
    return gross[te]+(demand-x)[te].sum(1),actions[te],s,cut

def main(verify):
    sample=episodes()
    m,a,q,tr,te,_=sample
    demand,u,_=features(a,q,BASE[0])
    x=demand.clip(max=1)
    v=run(sample,*BASE)
    c,act,s,cut=costs(sample,0,0)
    np.testing.assert_allclose(v.use,c)
    # Independent ledger from the action history only.
    a_spot=np.where(act==0,demand[te],demand[te]-x[te]).sum(1)
    np.testing.assert_allclose(a_spot,v.spot_use)
    np.testing.assert_allclose(a_spot+.6*(act==1).sum(1)+2.4*(act==2).sum(1),v.use)
    # Competitive one-decision rule: buy or use spot throughout based on
    # expected six-month first-block load within each initial-use stratum.
    load=x.sum(1)
    pred=np.zeros(len(x))
    for k in range(4):
        z=tr&(s[:,0]==k)
        pred[s[:,0]==k]=(load[z].sum()+10*load[tr].mean())/(z.sum()+10)
    v['fixed']=np.where(pred[te]>2.4,v.buy,v.wait)
    for h in [1,2]:
        v[f'stale{h}']=costs(sample,h,0)[0]
        v[f'refit{h}']=costs(sample,h,h)[0]
        np.testing.assert_allclose(v[f'refit{h}'],run(sample,*BASE,lag=h).use)
    # Change costs after the decision without adapting either policy.
    # Every overflow unit also bears the new price in the buy comparator.
    v['extra_spot']=v.spot_use-v.overflow
    v['saving']=v.buy-v.use
    rows=[]; alt=[]; use=[]
    for k,d in v.groupby('test'):
        w=d.groupby('provider')[['saving','extra_spot']].sum().to_numpy()
        draw=np.random.default_rng(101).integers(0,len(w),(5000,len(w)))
        total=w[draw].sum(1)
        assert (total[:,1]>0).all()
        br=total[:,0]/total[:,1]
        rec=d.saving.sum()/d.extra_spot.sum()
        for h in [0,.1,.25,.5,1]:
            b=d.buy+h*d.overflow; y=d.use+h*d.spot_use
            rows.append([k,h,b.mean(),y.mean(),100*(1-y.sum()/b.sum()),rec,*np.quantile(br,[.025,.975])])
        for j in ['buy','fixed','use','no_rent','simple','stale1','refit1','stale2','refit2']:
            alt.append([k,j,d[j].mean(),100*(1-d[j].sum()/d.buy.sum()),*paired(d,j)])
        for label,g in d.groupby('actions'):
            use.append([k,label,len(g),g.buy.mean(),g.use.mean(),g.saving.sum()])
    frames={'spot':pd.DataFrame(rows,columns='test surcharge buy_cost policy_cost pct breakeven lo hi'.split()),
            'controls':pd.DataFrame(alt,columns='test rule cost pct_vs_buy lo_vs_use hi_vs_use'.split()),
            'paths':pd.DataFrame(use,columns='test actions count buy policy saving_total'.split())}
    for n,t in frames.items():
        path=OUT/(n+'.csv')
        if verify: pd.testing.assert_frame_equal(t,pd.read_csv(path),atol=1e-10,rtol=1e-10)
        else: t.to_csv(path,index=False,float_format='%.12g')
    print('Volume:',a[te,12:].sum(),'codes:',m.provider[te].nunique(),'use cutpoints:',cut)
    print(frames['spot'].round(4).to_string(index=False))
    print(frames['controls'].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
