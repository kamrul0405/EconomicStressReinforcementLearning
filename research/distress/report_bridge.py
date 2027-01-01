"""Exploratory matched-report decomposition after decision_filter. No PPO refitting."""
import itertools, json, argparse
import pandas as pd
import numpy as np
import decision_filter as f
from decision_filter import m, se, S, B, OUT, ANCHORS, ROUTES, ECON, eu, TEST_ROUTES

def model_scale(occupancy,shock):
    m.profiles=np.array(list(itertools.product(occupancy,repeat=2)))
    m.shock=np.array(shock)

def decompose(grid,routes,menus,setting,design):
    bins=np.array([se.rs.signal_weights(s)[0] for s in routes])
    rows=[]
    for channel,C in {**f.channels(),'perfect':np.eye(B)}.items():
        if channel=='random': continue
        weights=C[bins]
        marginal=weights.mean(axis=0)
        # Exact independent reassignment: same marginal frequency of every report,
        # same contexts, economics and seed-specific policies, no true-route dependence.
        independent=np.broadcast_to(marginal,weights.shape)
        np.testing.assert_allclose(independent.sum(0),weights.sum(0))
        hidden=grid[...,0,:].mean((0,1,2))
        for key,rule in menus.items():
            v=grid.mean(axis=1)
            per_report=np.stack([np.take_along_axis(v,choice[None,:,:,None,None],axis=3)[...,0,:] for choice in rule],axis=1)
            def average(w):
                return np.einsum('ij,ijkst->st',w,per_report)/(len(routes)*m.K)
            real=average(weights)
            fake=average(independent)
            np.testing.assert_allclose(average(weights-independent)+fake,real,atol=1e-12)
            for n,s in enumerate(S):
                rows.append([design,setting,channel,key,str(s),hidden[n,0],fake[n,0],real[n,0],
                             fake[n,0]-hidden[n,0],real[n,0]-fake[n,0],real[n,0]-hidden[n,0],
                             100*(real[n,1]-hidden[n,1])])
    return rows

def main(verify):
    data=json.loads(open('results/nhs_calibration.json').read())
    old=m.profiles,m.shock
    rows=[]
    try:
        policies=[se.load(s) for s in S]
        pol=np.stack([z for menu in policies for z in [menu[0],*menu[-B:]]])
        frozen=f.select(f.values(pol,ANCHORS,eu.TRAIN))
        for tag,occ,shock in [('US',m.occ,old[1]),('occupancy_only',data['occ'],old[1]),
                              ('shock_only',m.occ,data['shock']),('NHS',data['occ'],data['shock'])]:
            model_scale(occ,shock)
            local=f.select(f.values(pol,ANCHORS,eu.TRAIN))
            menus={k:frozen[k] for k in ['follow','filter','blind']}
            menus.update(local_filter=local['filter'],local_blind=local['blind'])
            for design,routes,params in [('new',ROUTES,ECON),('legacy',TEST_ROUTES,eu.TEST)]:
                grid=f.values(pol,routes,params)
                rows.extend(decompose(grid,routes,menus,tag,design))
    finally:
        m.profiles,m.shock=old
    df=pd.DataFrame(rows,columns='grid scale law rule seed hidden shuffled reported mix alignment total served_delta_pp'.split())
    np.testing.assert_allclose(df.mix+df.alignment,df.total,atol=1e-12)
    assert df[df.rule.str.endswith('blind')].alignment.abs().max()<1e-12
    df['learner']=np.where(df.seed=='DP','DP','PPO')
    keys=['grid','scale','law','rule','learner']
    summary=df.groupby(keys,as_index=False)[['hidden','shuffled','reported','mix','alignment','total','served_delta_pp']].mean()
    for k in ['total','alignment']:
        summary['positive_'+k]=df.assign(pos=df[k]>1e-10).groupby(keys).pos.sum().to_numpy()
    prior=pd.read_csv(OUT/'seeds.csv',dtype={'seed':str})
    z=df[(df.grid=='new')&df.scale.isin(['US','NHS'])&(df.law!='perfect')].merge(prior,left_on=['scale','law','rule','seed'],right_on=['scale','channel','rule','seed'],validate='1:1')
    assert len(z)==2*3*3*len(S)
    np.testing.assert_allclose(z.reported,z.npv,atol=1e-11)
    legacy=df[(df.grid=='legacy')&(df.scale=='US')&(df.rule=='follow')&(~df.seed.isin(['DP',str(se.SEED)]))]
    np.testing.assert_allclose(legacy.groupby('law').total.mean().loc[['adjacent','diffuse']],[.000283,-.000793],atol=1e-6)
    for name,frame in [('bridge_seeds',df),('bridge',summary)]:
        file=OUT/(name+'.csv')
        if verify: pd.testing.assert_frame_equal(pd.read_csv(file,dtype={'seed':str}),frame,atol=1e-10,rtol=1e-10)
        else: frame.to_csv(file,index=False,float_format='%.13g')
    print(summary.query("learner=='PPO' and rule=='follow' and law in ('diffuse','perfect')").to_string(index=False))
    print(summary.query("learner=='PPO' and scale=='NHS' and law=='diffuse'").to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
