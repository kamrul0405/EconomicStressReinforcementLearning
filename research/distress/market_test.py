"""No fit to equity returns. Quarterly accounting screen; 100% gross capital."""
from pathlib import Path
import numpy as np,pandas as pd
import argparse
O=Path('results/market')
COST=.002+.02/8
HARD=.005+.05/8
def save(file,d,verify):
    path=O/(file+'.csv')
    if verify: pd.testing.assert_frame_equal(pd.read_csv(path),d.reset_index(drop=True),check_dtype=False,atol=1e-8,rtol=1e-8)
    else:d.to_csv(path,index=False,float_format='%.12g')
def book(x,sig,ret='ret',minimum=True):
    f=x[x.above5==1].copy() if minimum else x.copy()
    f=f.dropna(subset=[sig]).sort_values(['entry','basket',sig,'ticker'])
    assert not f[ret].isna().any()
    by=f.groupby(['entry','basket'])
    n=by.ticker.transform('size'); ix=by.cumcount(); k=n//3
    f['side']=np.where(ix<k,-1,np.where(ix>=n-k,1,0))
    f=f[f.side!=0].copy()
    f['w']=f.side/(2*f.groupby('entry').basket.transform('nunique')*f.groupby(['entry','basket','side']).side.transform('size'))
    f['pnl']=f.w*f[ret]
    np.testing.assert_allclose(f.groupby('entry').w.sum(),0,atol=1e-9)
    np.testing.assert_allclose(f.w.abs().groupby(f.entry).sum(),1)
    z=f.groupby('entry').agg(exit=('exit','first'),gross=('pnl','sum'),baskets=('basket','nunique'),positions=('ticker','size'))
    z['long']=2*f[f.w>0].groupby('entry').pnl.sum()
    z['short_underlying']=-2*f[f.w<0].groupby('entry').pnl.sum()
    z['net']=z.gross-COST
    z['hard']=z.gross-HARD
    return f,z

def report(q):
    a=q.net.to_numpy()
    m=len(a)
    if m<1:return [0]+[np.nan]*12
    idx=(np.random.default_rng(418).integers(0,m,(10000,(m+3)//4,1))+np.arange(4))%m
    y=400*a[idx.reshape(10000,-1)[:,:m]].mean(1)
    nav=np.r_[1,np.cumprod(1+a)]
    return [m,400*q.gross.mean(),400*a.mean(),400*q.hard.mean(),*np.quantile(y,[.025,.975]),
            100*(a>0).mean(),100*a.min(),100*(nav/np.maximum.accumulate(nav)-1).min(),
            400*q.long.mean(),400*q.short_underlying.mean(),400*np.delete(a,a.argmax()).mean() if m>1 else np.nan,
            100*(nav[-1]**(4/m)-1)]
def main(verify):
    x=pd.read_csv(O/'snapshots.csv'); b=pd.read_csv(O/'benchmark.csv').pivot(index='entry',columns='ticker',values='ret')
    assert (x.filed<=x.cut).all() and (x.cut<x.entry).all() and (x.entry<x.exit).all()
    assert not x.duplicated(['ticker','entry']).any()
    assert np.allclose(x.level,100*(x.ocf-x.capex)/x.revenue)
    reps=x.basket.str.startswith('rep_')
    # Control comparison uses a separate common sample, not used for the main result.
    rows=[];quarters=[];holdings=[];drop=[];names=[];tests=[]
    for basket,y in [('primary',x[~reps]),('replication',x[reps])]:
        matched=y.dropna(subset=['chg','mom','sales','cash','level'])
        for label,s,metric,ret,screen in [('change',y,'chg','ret',True),('delay',y,'chg','delay',True),('all_prices',y,'chg','ret',False)]+[('common_'+k,matched,k,'ret',True) for k in ('chg','cash','mom','sales','level')]:
            f,q=book(s,metric,ret,screen)
            q=q.join(b)
            quarters.append(q.reset_index().assign(sample=basket,strategy=label))
            for a,t in [('full',q),('early',q[q.exit<'2021']),('late',q[q.exit>='2021'])]:
                rows.append([basket,label,a,*report(t)])
            if label!='change':continue
            holdings.append(f[['entry','exit','ticker','basket','period','filed','chg','w','pnl']].assign(sample=basket))
            contrib=f.groupby('ticker').pnl.sum().sort_values(ascending=False)
            for k,total in contrib.items():
                _,removed=book(s[s.ticker!=k],metric)
                drop.append([basket,k,total*100,400*removed.net.mean(),len(removed),k==contrib.index[0]])
            for k,d in s.groupby('basket'):
                _,sub=book(d,metric)
                if len(sub):names.append([basket,k,*report(sub)])
            # Simple beta check. Not a comprehensive risk factor model.
            mat=np.column_stack([np.ones(len(q)),q.SPY,q.XLV-q.SPY])
            coef=np.linalg.lstsq(mat,q.net,rcond=None)[0]
            r=q.net-mat@coef
            tests.append([basket,400*coef[0],coef[1],coef[2],100*(q.long-q.XLV).mean(),100*(q.short_underlying-q.XLV).mean(),q.long.mean()*400,q.short_underlying.mean()*400,100*q.gross.mean(),q.baskets.mean(),q.positions.mean()])
    names0='n gross net hard lo hi wins worst maxdd long_mean short_stock_mean omit_best cagr'.split()
    frames={'performance':pd.DataFrame(rows,columns=['sample','strategy','period',*names0]),
     'quarters':pd.concat(quarters,ignore_index=True),'holdings':pd.concat(holdings,ignore_index=True),
     'omissions':pd.DataFrame(drop,columns='sample ticker cumulative_contribution net_excluding n top'.split()),
     'sectors':pd.DataFrame(names,columns=['sample','basket',*names0]),
     'market_check':pd.DataFrame(tests,columns='sample intercept market_beta sector_beta long_minus_xlv_q short_stock_minus_xlv_q long_mean short_stock_mean break_even_q avg_baskets avg_positions'.split())}
    for k,v in frames.items(): save(k,v,verify)
    print(frames['performance'].query("strategy=='change' or period=='full'")[['sample','strategy','period','n','gross','net','hard','lo','hi','wins','worst','maxdd','omit_best']].round(2).to_string(index=False))
    print(frames['sectors'][['basket','n','net','lo','hi','wins']].round(2).to_string(index=False))
    print(frames['omissions'].query('top').to_string(index=False))
    print(frames['market_check'].round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
