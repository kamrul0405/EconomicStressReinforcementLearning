"""Replication, rate regime and peer-relative attribution, all reported."""
from market_test import *
def extra(verify):
    dx=pd.read_csv(O/'snapshots.csv')
    u=dx.basket.str.startswith('rep_')
    alt=pd.read_csv('results/market_challenge/snapshots.csv')
    rates=pd.read_csv('results/market_challenge/rates.csv')
    assert (rates.observation_date<=rates.cut).all()
    dates=pd.concat([dx,alt])[['entry','cut']].drop_duplicates().merge(rates,on='cut',validate='1:1')
    assert len(dates)==50
    dates=dates.set_index('entry').DGS3MO
    outputs=[];ls=[];slope=[];drop=[];legs=[];detail=[];chall=[]
    for sample,y in [('original',dx[~u]),('replication',dx[u]),('challenge',alt)]:
        f,q=book(y,'chg')
        assert len(q)==50
        if sample=='challenge':chall.append(f[['entry','exit','ticker','basket','period','filed','chg','w','pnl']])
        valid=y[y.above5==1]
        valid=valid[valid.groupby(['entry','basket']).ticker.transform('size')>=3]
        # Equal-weight all members of each traded peer basket, then equal baskets.
        bench=valid.groupby(['entry','basket']).ret.mean().groupby(level=0).mean()
        q['peers']=bench
        q['long_edge']=q.long-q.peers
        q['short_edge']=q.peers-q.short_underlying
        q['rate']=dates
        q['late']=q.exit>='2021'
        q['high']=q.rate>=3
        np.testing.assert_allclose((q.long_edge+q.short_edge)/2,q.gross)
        detail.append(q.reset_index().assign(sample=sample))
        for name,v in [('full',q),('early',q[~q.late]),('late',q[q.late]),('high',q[q.high]),('low',q[~q.high]),('late_low',q[q.late&~q.high])]:
            if len(v)<2:continue
            a=report(v)
            ls.append([sample,name,*a,200*v.long_edge.mean()-.1*4,200*v.short_edge.mean()-1.4])
            c=f[f.entry.isin(v.index)].groupby('ticker').pnl.sum().idxmax()
            _,other=book(y[y.ticker!=c],'chg')
            ex=other.reindex(v.index)
            drop.append([sample,name,c,400*ex.net.mean(),len(ex.dropna())])
        for k in ['chg','cash','sales','level','mom']:
            _,p=book(y.dropna(subset=['mom']),k)
            for label,v in [('full',p),('later',p[p.exit>='2021']),('high',p[dates.reindex(p.index)>=3])]:
                outputs.append([sample,k,label,len(v),400*v.net.mean(),400*v.hard.mean()])
        for k,z in [('rate',np.c_[np.ones(50),q.rate]),('rate_time',np.c_[np.ones(50),q.rate,np.arange(50)/4])]:
            coef=np.linalg.lstsq(z,q.net.to_numpy()*400,rcond=None)[0]
            slope.append([sample,k,coef[1],coef[-1] if k=='rate_time' else 0])
        for t in f.ticker.unique():
            _,without=book(y[y.ticker!=t],'chg')
            legs.append([sample,t,400*without.net.mean(),400*without[without.exit>='2021'].net.mean()])
    fields='sample split n gross net hard lo hi wins worst maxdd long_mean short_stock_mean omit_best cagr long_contribution short_contribution'.split()
    d=pd.DataFrame(ls,columns=fields)
    np.testing.assert_allclose(d.net,d.long_contribution+d.short_contribution)
    save('regimes',d,verify)
    save('controls',pd.DataFrame(outputs,columns='sample metric period n net hard'.split()),verify)
    save('rate_fit',pd.DataFrame(slope,columns='sample model rate_slope time_slope'.split()),verify)
    save('drop_top',pd.DataFrame(drop,columns='sample period best without_best n'.split()),verify)
    save('leg_detail',pd.concat(detail,ignore_index=True),verify)
    save('without_issuer',pd.DataFrame(legs,columns='sample omitted full late'.split()),verify)
    save('challenge_trades',chall[0],verify)
    print(d[['sample','split','n','net','lo','hi','hard','long_contribution','short_contribution']].round(2).to_string(index=False))
    print(pd.DataFrame(drop).round(3).to_string(index=False))
    print(pd.DataFrame(slope).round(2).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    extra(p.parse_args().verify)