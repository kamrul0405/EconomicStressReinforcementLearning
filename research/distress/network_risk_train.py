"""Anticipate contract carry-over with fitted Q; compare arms with the same histories."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from network_risk import OUT, D, np, pd, panel, components, backward, observe, argparse
from feed_fitted import basis

def eligible(e,activity,fit):
    meta=e['meta']
    ahead=np.full((len(meta),6),np.nan)
    for start,g in meta.groupby('origin'):
        if start>('2024-03' if fit else '2025-11'): continue
        months=pd.period_range(pd.Period(start)+6,periods=6,freq='M').astype(str)
        assert months[-1]<=('2025-02' if fit else '2026-10')
        ahead[g.index]=activity.loc[g.provider,months].to_numpy()
    complete=np.bincount(e['id'],weights=np.isnan(ahead).any(1))==0
    ok=complete[e['id']]
    ids=pd.factorize(e['id'][ok])[0]
    w=e['w'][ok]
    extra=np.minimum(w[:,None],np.maximum(ahead[ok]-10*w[:,None],0))
    assert np.isfinite(extra).all()
    return dict(meta=meta[ok],w=w,id=ids,tot=np.bincount(ids,weights=w),x=e['x'][:,ok],
                use=e['use'][:,ok],d=e['d'][ok],credit=.6*extra.cumsum(1)/w[:,None])

def solve(tr,te,h):
    """Same quadratic basis, ridge and shadow prices as backward, plus terminal use."""
    loads=tr['d'].clip(max=1)
    credit=tr['credit'][:,h-1:h] if h else np.zeros((len(loads),1))
    multipliers=np.arange(10,21)[None]/10
    waiting=np.zeros((len(loads),11))
    plans=[np.zeros((11,len(e['w']),6),dtype=int) for e in [tr,te]]
    for t in reversed(range(6)):
        x,z=(basis(e,0,t,False) for e in [tr,te])
        y=np.column_stack((loads[:,t],loads[:,t+1:].sum(1),credit,waiting))
        coeff=np.linalg.solve(x.T@x+2*np.eye(x.shape[1]),x.T@y)
        for i,X in enumerate([x,z]):
            pred=X@coeff
            rent=multipliers*pred[:,:1].clip(0,1)-.6
            # Only within-window avoided spot costs use the shadow price.
            buy=multipliers*pred[:,1:2].clip(0,5-t)-2.4+pred[:,2:3].clip(0,.6*h)
            defer=pred[:,3:].clip(min=0)
            values=np.stack((defer,defer+rent,buy),axis=-1)
            plans[i][:,:,t]=values.argmax(2).T
            if i==0: waiting=values.max(2)
    if not h:
        # The no-carry recurrence must recover the original fitted-Q actions exactly.
        for a,b in zip(plans,backward(tr,te,0,1,False)):np.testing.assert_array_equal(a,b)
    return plans

def cash(e,a,h):
    v=components(e,a,1,1)
    rights=e['credit'][:,h-1] if h else np.zeros_like(e['w'])
    c=np.bincount(e['id'],weights=rights*e['w']*(a==2).any(1))
    assert np.all(c<=h*.6*v[:,2]+1e-7)
    return np.stack((v[:,0],v[:,2],c,v[:,0]-c),axis=1)

def run(verify):
    source=pd.read_csv(D.parent/'modalities.csv')
    rows=[]
    for s in ['MRI','CT']:
        aw=source[source.test==s].pivot(index='provider',columns='month',values='activity')
        for fold in range(8):
            a,b=[eligible(panel(s,fold,fit,True),aw,fit) for fit in [True,False]]
            for col in ['parent','provider']: assert not set(a['meta'][col])&set(b['meta'][col])
            assert a['meta'].origin.max()=='2024-03'
            assert b['meta'].origin.min()=='2025-05'
            groups=b['meta'].drop_duplicates(['origin','parent'])
            for mask in [7,28]:
                tr,te=observe(a,mask),observe(b,mask)
                for h in [0,3,6]:
                    trplans,teplans=solve(tr,te,h)
                    j=np.argmin([cash(tr,x,h)[:,3].sum() for x in trplans])
                    if not h:
                        original=teplans[j]
                        continue
                    base=cash(te,original,h);new=cash(te,teplans[j],h)
                    for g,old,n in zip(groups.itertuples(),base,new):
                        rows.append([s,mask,h,fold,g.parent,g.origin,*old,*n,1+j/10])
    d=pd.DataFrame(rows,columns='service mask months fold region start old_bill old_buy old_credit old_net bill buy credit net shadow'.split())
    assert not d.duplicated(['service','mask','months','region','start']).any()
    out=[]
    for (s,m,h),g in d.groupby(['service','mask','months']):
        assert len(g)==66
        r=g.groupby('region')[['old_bill','old_net','net','old_buy','buy']].sum()
        n=len(r);assert n==34
        z=r.old_net-r.net
        w=np.random.default_rng(8083).multinomial(n,np.full(n,1/n),10000)
        ci=np.percentile(100*(w@z.values)/(w@r.old_bill.values),[2.5,97.5])
        out.append([s,m,h,n,r.old_bill.sum(),r.old_buy.sum(),r.buy.sum(),r.old_net.sum(),r.net.sum(),
                    100*z.sum()/r.old_bill.sum(),*ci,int((z>1e-7).sum())])
    summary=pd.DataFrame(out,columns='service mask months groups reference_bill old_buy new_buy old_net new_net gain_pct low high improved'.split())
    if not verify: OUT.mkdir(exist_ok=True,parents=True)
    for name,t in [('refit',summary),('refit_group',d)]:
        p=OUT/(name+'.csv')
        if verify:pd.testing.assert_frame_equal(t,pd.read_csv(p),rtol=1e-8,atol=1e-7,check_dtype=False)
        else:t.to_csv(p,index=False,float_format='%.12g')
    print(summary.round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)

