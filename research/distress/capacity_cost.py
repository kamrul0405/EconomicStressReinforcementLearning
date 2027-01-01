"""Follow-up mechanism audit. Do not confuse correct-bin reports with perfect foresight."""
import argparse,json
import numpy as np
import pandas as pd
import decision_filter as f
from decision_filter import m, S, se, OUT, B, ANCHORS, TEST_ROUTES, ROUTES, ECON, eu, ru
from report_bridge import model_scale

def audit(occ,shock,menus,design,shares,params):
    model_scale(occ,shock)
    cuts=f.select(f.values(np.stack([p for z in menus for p in [z[0],*z[-B:]]]),ANCHORS,eu.TRAIN))
    fitted=se.rs.by_bin()
    baseline=eu.policies(eu.average(fitted))
    correct=np.stack([eu.policies(t) for t in fitted])
    bins=np.array([se.rs.signal_weights(s)[0] for s in shares])
    # Supply every method the same opportunity set for each true route.
    base=[np.zeros_like(baseline),baseline,*correct]
    for n,z in enumerate(menus):
        sub=np.stack([z[0],*z[-B:]])
        pick=cuts['blind'][0,:,n]
        blind=np.stack([sub[u,:,k] for k,u in enumerate(pick)],axis=1)
        base.extend([blind,*z])
    pol=np.stack(base)
    w,fees,demand=f.visits(pol)
    results=[]
    for i,s in enumerate(shares):
        b=bins[i]
        ix=[0,1,2+b]
        labels=[('control','wait'),('localDP','blind'),('localDP','clean')]
        for n,seed in enumerate(S):
            offset=2+B+n*(2+2*B)
            ix.extend([offset,offset+1,offset+2+b,offset+2+B+b])
            labels.extend([(str(seed),t) for t in ['local_menu','hidden','clean','aware']])
        tabs=[ru.tables(*e,s) for e in params]
        cs,ss,_,_,cost=map(np.array,zip(*tabs))
        def spread(t):
            return np.stack([t[:,k//3].reshape(len(t),-1)@w[k,ix].T for k in range(m.K)],axis=1)
        def pay(which):
            return np.einsum('hu,knu->hkn',cost[:,which],fees[:,ix,which])
        cap=pay(slice(1,3));temp=pay(slice(3,5));gross=spread(cs)
        net=gross-cap-temp
        fraction=spread(ss)/demand[None,:,None]
        for h,k in [(0,0),(-1,-1)]:
            ref=ru.evaluate_many(tabs[h],k%m.K,pol[ix])
            np.testing.assert_allclose(ref[:,0],net[h,k],atol=1e-11)
        for j,(seed,label) in enumerate(labels):
            results.append([design,s,seed,label,*[x[:,:,j].mean() for x in (gross,cap,temp,net,fraction)]])
    return results

def main(verify):
    nhs=json.loads((OUT.parent/'nhs_calibration.json').read_text())
    original=m.profiles,m.shock
    menus=[se.load(s) for s in S]
    rows=[]
    try:
        for scale,oc,sh in [('US',m.occ,original[1]),('occupancy_only',nhs['occ'],original[1]),
                            ('shock_only',m.occ,nhs['shock']),('NHS',nhs['occ'],nhs['shock'])]:
            for design,shares,params in [('new',ROUTES,ECON),('legacy',TEST_ROUTES,eu.TEST)]:
                rows.extend([[scale,*r] for r in audit(oc,sh,menus,design,shares,params)])
    finally:
        m.profiles,m.shock=original
    detail=pd.DataFrame(rows,columns='scale grid share seed rule gross capex temporary npv service'.split())
    detail['family']=detail.seed.where(~detail.seed.str.isnumeric(),'PPO')
    np.testing.assert_allclose(detail.gross-detail.capex-detail.temporary,detail.npv,atol=1e-12)
    fields=['gross','capex','temporary','npv','service']
    report=detail.groupby(['scale','grid','family','rule'],as_index=False)[fields].mean()
    prior=pd.read_csv(OUT/'bridge.csv')
    for rule,source in [('aware','follow'),('local_menu','local_blind')]:
        z=report.query("family=='PPO' and rule==@rule").merge(prior.query("learner=='PPO' and law=='perfect' and rule==@source"),on=['scale','grid'])
        assert len(z)==8
        np.testing.assert_allclose(z.npv,z.reported,atol=1e-11)
    paired=detail[detail.family=='PPO'].groupby(['scale','grid','seed','rule']).npv.mean().unstack()
    paired['clean_minus_hidden']=paired.clean-paired.hidden
    paired['clean_minus_local']=paired.clean-paired.local_menu
    paired=paired.reset_index()
    print(report.query("grid=='new' and family!='DP'").round(6).to_string(index=False))
    print(paired.groupby(['grid','scale']).clean_minus_hidden.agg(['min','mean','max']))
    for name,frame in [('spend_detail',detail),('spend',report),('spend_pairs',paired)]:
        path=OUT/(name+'.csv')
        if verify: pd.testing.assert_frame_equal(pd.read_csv(path,dtype={'seed':str}),frame,atol=1e-10,rtol=1e-10,check_names=False)
        else: frame.to_csv(path,index=False,float_format='%.13g')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
