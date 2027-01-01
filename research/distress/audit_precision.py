"""Independent posterior-weighted Bellman solver and audit-price sensitivity."""
from audit_information import *
def once(env,site,acc):
    # Only one report before the first decision; no feedback thereafter.
    # Equal base rates and symmetric error => P(true label=report | report)=acc.
    cash,service,_,_,cost,_=env
    truth=np.array([0,0,1,1] if site=='A' else [0,1,0,1])
    post=np.where(truth[None,:]==np.arange(2)[:,None],acc,1-acc)/2
    assert np.allclose(post.sum(1),1)
    reward=(post@cash.reshape(4,-1)).reshape(2,6,5,3)
    served=(post@service.reshape(4,-1)).reshape(2,6,5,3)
    v=np.zeros((3,2,6,3));y=np.zeros_like(v)
    for _ in range(6):
        nxt=v[:,:,nextk.clip(min=0)]
        q=-cost+g*np.einsum('jrk,jiauk->jiaru',P,nxt+reward)
        u=np.argmax(np.where(ok[:,None,:],q,-np.inf),axis=-1)[...,None]
        v=np.take_along_axis(q,u,axis=-1)[...,0]
        s=g*np.einsum('jrk,jiauk->jiaru',P,y[:,:,nextk.clip(min=0)]+served)
        y=np.take_along_axis(s,u,axis=-1)[...,0]
    return v[:,:,0,2].mean(1),y[:,:,0,2].mean(1),u[:,:,0,2,0]

def main(verify):
    z=pd.read_csv(D/'audit_value/timing.csv')
    rows=[];bounds=[]
    for market in ['US','NHS']:
        env=setup(market,.10,.34,.08)
        t=z[(z.market==market)&(z.deploy==.10)&(z.extra==.34)&(z.build==.08)]
        none=t[t.feedback=='none'].sort_values('rho')
        early=none.full.mean();base=none.blind.mean();late=t[t.feedback=='reveal'].history.mean()
        for site in ['A','B']:
            last=-np.inf
            for accuracy in np.linspace(.5,1,51):
                v,y,u=once(env,site,accuracy)
                assert v.mean()>=last-1e-10
                last=v.mean()
                if accuracy==.5:np.testing.assert_allclose(v,none.blind,atol=1e-9)
                if accuracy==1:np.testing.assert_allclose(v,none[site],atol=1e-9)
                for j,rho in enumerate(rhos):
                    rows.append([market,site,accuracy,rho,v[j],y[j],*u[j]])
            lo=.5;hi=1.
            if last>late+1e-10:
                for step in range(35):
                    mid=(lo+hi)/2
                    if once(env,site,mid)[0].mean()>late+1e-10:hi=mid
                    else:lo=mid
            else:hi=-1
            bounds.append([market,site,base,late,last,early,(last-base)/(early-base),hi])
    v=save('quality',rows,'market site accuracy rho value served low_action high_action',verify)
    b=save('boundaries',bounds,'market site blind delayed site_only full fraction accuracy_to_beat_delayed',verify)
    print(b.to_string(index=False))
    print(v[(v.market=='US')&v.accuracy.isin([.8,.9,1])].round(5).to_string(index=False))
    print(z.query("market=='US' and feedback=='none'").groupby(['deploy','extra','build']).size().value_counts())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)

