"""Is the flexibility result robust to capacity measured before replay?"""
import argparse,pandas as pd,numpy as np
from region_pool import paths,totals
from region_waits import O,save

def main(verify):
    lines=[];ratios=[]
    for mode,sites,grp,labels,w,load,plans in paths():
        for clock,unit in [('paired',w),('first',sites.baseline.to_numpy()*.1)]:
            base=totals(unit,grp)[:,None,None]
            for pct in np.arange(5,15.01,.25):
                capacity=pct/10*base
                result={}
                for name in ['buy','adaptive']:
                    d,fee=plans[name]
                    risk=np.maximum(totals(d,grp)-capacity,0)
                    result[name]=(risk.sum(),fee.sum()+d.sum()+risk.sum())
                gap,cost=result['adaptive']
                gap_b,cost_b=result['buy']
                lines.append([mode,clock,pct,gap,100*gap/load.sum(),cost,gap_b,cost_b,100*(1-cost/cost_b)])
                if pct==10:
                    d=plans['adaptive'][0]
                    protected=np.minimum(d,.25*unit[:,None,None])
                    locked=np.maximum(totals(d-protected,grp)-.75*capacity,0)
                    extra=(locked-risk).sum((1,2))
                    assert extra.min()>-1e-8
                    biggest=extra.argmax()
                    ratios.append([mode,clock,locked.sum(),gap,100*(locked.sum()/gap-1),labels[biggest],
                                   extra[biggest],100*extra[biggest]/extra.sum() if extra.sum()>1e-7 else 0,
                                   100*(extra.sum()-extra[biggest])/(gap-risk[biggest].sum())])
    x=pd.DataFrame(lines,columns='test sizing capacity_pct uncovered pct cost buy_gap buy_cost saving_pct'.split())
    y=pd.DataFrame(ratios,columns='test sizing locked pooled change_pct largest extra top_share excluding_pct'.split())
    print(y.round(4).to_string(index=False))
    print(x[x.capacity_pct.isin([5,10,15])].round(3).to_string(index=False))
    save('curve',x,verify);save('concentration',y,verify)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
