"""Calendar-matched diagnostic; indicative only since the rate question followed the time split."""
from market_test import *
def main(verify):
    d=pd.read_csv(O/'leg_detail.csv')
    x=pd.read_csv(O/'snapshots.csv')
    y=pd.read_csv('results/market_challenge/snapshots.csv')
    sets={'original':x[~x.basket.str.startswith('rep_')],'replication':x[x.basket.str.startswith('rep_')],'challenge':y}
    times=d.query("sample=='original'").set_index('entry').rate.sort_index()
    dates=times.index
    assert len(dates)==50 and (times>=3).sum()==16
    values=[];rows=[]
    for sample,s in sets.items():
        warning=pd.read_csv(O/'price_review.csv').ticker.tolist()
        for k,signal in [('change','chg'),('cash','cash'),('level','level'),('momentum','mom'),('sales','sales'),('delay','chg'),('no_screen','chg'),('omit_flagged','chg'),('omit_best_high','chg')]:
            a=s.copy()
            if k=='omit_flagged':a=a[~a.ticker.isin(warning)]
            if k=='omit_best_high':
                trades=book(s,'chg')[0]
                leader=trades[trades.entry.isin(times[times>=3].index)].groupby('ticker').pnl.sum().idxmax()
                a=a[a.ticker!=leader]
            _,q=book(a,signal,'delay' if k=='delay' else 'ret',k!='no_screen')
            q=q.reindex(dates)
            assert q.net.notna().all()
            values.append(q.net.rename('net').reset_index().assign(sample=sample,rule=k))
    v=pd.concat(values,ignore_index=True)
    p=v.groupby(['entry','rule']).net.mean().unstack().sort_index()
    p['rate']=times
    p['high']=times>=3
    for group,frame in [('full',p),('early',p.iloc[:27]),('later',p.iloc[27:]),('high',p[p.high]),('low',p[~p.high])]:
        m=len(frame)
        ix=(np.random.default_rng(181).integers(0,m,(10000,(m+3)//4,1))+np.arange(4))%m
        ix=ix.reshape(len(ix),-1)[:,:m]
        for label in [*p.columns[:-2],'stress','excess_vs_level','excess_vs_cash']:
            r=frame.change if label=='change' else (frame.change-.00675 if label=='stress' else (frame.change-frame[label[10:]] if label.startswith('excess_vs_') else frame[label]))
            a=r.to_numpy()*400
            rows.append([group,label,m,a.mean(),*np.quantile(a[ix].mean(1),[.025,.975]),(a>0).sum(),np.delete(a,a.argmax()).mean()])
    out=pd.DataFrame(rows,columns='period rule n net lo hi wins without_best_period'.split())
    p.columns.name=None  # CSV stores labels but not the pivot-axis name.
    save('calendar',p.reset_index(),verify);save('combined',out,verify)
    print(out.query("rule=='change' or period=='high'").round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
