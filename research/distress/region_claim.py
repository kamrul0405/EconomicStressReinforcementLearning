"""Secondary audit: who gains from a first claim over existing fallback slots?"""
from region_pool import paths
from region_waits import O,save
import pandas as pd
import numpy as np
import argparse

def credit(x,capacity):
    total=x.sum(0)
    return x*np.minimum(1,capacity/np.maximum(1e-12,total))

def main(verify):
    detail=[];sums=[];loo=[]
    for mode,sites,grp,labels,w,load,strategies in paths():
        spot,fees=strategies['adaptive']
        buying,bill=strategies['buy']
        for cap in [.5,1.,1.5]:
            for j,k in enumerate(labels):
                who=grp==j;d=spot[who].reshape(-1,12);y=buying[who].reshape(-1,12)
                names=sites.provider.to_numpy()[who]
                block=w[who,None];c=cap*block.sum()
                normal=d-credit(d,c)
                assert np.allclose(normal.sum(0),np.maximum(0,d.sum(0)-c))
                base=fees[who].sum()+d.sum()+normal.sum()
                purchase=bill[who].sum()+y.sum()+np.maximum(0,y.sum(0)-c).sum()
                loo.append([mode,cap,k,base,purchase,purchase-base])
                for share in [.125,.25,.5]:
                    reserve=share*block
                    guaranteed=np.minimum(d,reserve)
                    residual=d-guaranteed
                    unused=reserve-guaranteed
                    for release in [0.,.5,1.]:
                        left=c-reserve.sum()+release*unused.sum(0)
                        new=residual-credit(residual,left)
                        assert new.min()>-1e-8
                        if release==1: np.testing.assert_allclose(new.sum(0),normal.sum(0),atol=1e-8)
                        sums.append([mode,cap,k,share,release,normal.sum(),new.sum(),unused.sum(),len(names)])
                        # In each separate replay only one provider has the option.
                        for z,n in enumerate(names):
                            net=d.copy(); net[z]-=guaranteed[z]
                            rest=c-reserve[z]+release*unused[z]
                            after=net-credit(net,rest)
                            benefit=normal[z].sum()-after[z].sum()
                            peer=(after-normal).sum()+benefit
                            assert benefit>=-1e-7 and peer>=-1e-7
                            if release==1: np.testing.assert_allclose(peer,benefit,atol=1e-8)
                            detail.append([mode,cap,k,n,share,release,benefit,peer,peer-benefit,12*block[z,0],normal[z].sum()])
    p=pd.DataFrame(detail,columns='test cap parent code share release avoided peers net_change block_total prior'.split())
    g=pd.DataFrame(sums,columns='test cap parent share release prior short unused n'.split())
    h=pd.DataFrame(loo,columns='test cap parent adaptive purchase saving'.split())
    h['other_saving']=h.groupby(['test','cap']).saving.transform('sum')-h.saving
    h['other_pct']=100*h.other_saving/(h.groupby(['test','cap']).purchase.transform('sum')-h.purchase)
    p['gains']=p.avoided>1e-7
    p['worth_fee']=p.avoided>.05*p.block_total
    key=['test','cap','share','release']
    one=p.groupby(key,as_index=False)[['avoided','peers','net_change','prior','gains','worth_fee']].sum()
    all_sites=g.groupby(key,as_index=False)[['prior','short','unused','n']].sum()
    budget=pd.read_csv(O/'pool_cost.csv').query("rule=='adaptive' and guarantee=='carve'").sort_values(['test','cap'])
    np.testing.assert_allclose(all_sites.query('share==.25 and release==0').short,budget.uncovered,atol=1e-7)
    for name,t in [('single_claim',one),('joint_claim',all_sites),('claims_by_pool',g),('exclusion',h)]:
        save(name,t,verify)
    print(one.query('share==.25 and cap==1').round(3).to_string(index=False))
    print(all_sites.query('share==.25 and cap==1').round(3).to_string(index=False))
    print(h.groupby(['test','cap']).other_pct.agg(['min','max']))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
