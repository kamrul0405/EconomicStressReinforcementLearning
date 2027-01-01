"""A second implementation of rank assignment, locked seasonal comparisons and concentration."""
from market_test import *
def check(verify):
    data=pd.concat([pd.read_csv(O/'snapshots.csv'),pd.read_csv('results/market_challenge/snapshots.csv')])
    assert (data.filed<=data.cut).all() and (data.cut<data.entry).all() and (data.entry<data.exit).all()
    # Calendar quarters, recreated from a manual sort and binned contributions.
    trades=pd.concat([pd.read_csv(O/'holdings.csv'),pd.read_csv(O/'challenge_trades.csv')])
    ledger=pd.read_csv(O/'leg_detail.csv')
    cal=pd.read_csv(O/'calendar.csv')
    g=pd.read_csv(O/'extra_weights.csv').merge(pd.read_csv(O/'extra_returns.csv'),validate='1:1')
    observations=[]
    for (entry,basket),d in data[data.above5==1].groupby(['entry','basket']):
        m=len(d)//3
        selected=trades[(trades.entry==entry)&(trades.basket==basket)]
        if not m:
            assert selected.empty
            continue
        stocks=sorted(zip(d.chg,d.ticker))
        assert sorted(selected[selected.w>0].ticker)==sorted(s for _,s in stocks[-m:])
        assert sorted(selected[selected.w<0].ticker)==sorted(s for _,s in stocks[:m])
        assert len(selected)==2*m
    for (date,sample),f in trades.groupby(['entry','sample']):
        d=ledger[(ledger.entry==date)&(ledger['sample']==sample.replace('primary','original'))]
        np.testing.assert_allclose(f.pnl.sum()-COST,d.net.item(),atol=1e-9)
        np.testing.assert_allclose(f.w.abs().sum(),1,atol=1e-9)
    for date,t in ledger.groupby('entry'):
        assert len(t)==3
        np.testing.assert_allclose(cal[cal.entry==date].change.item(),t.net.mean(),atol=1e-9)
    # Neutral pair/basket deletion, rather than dropping one side and retaining directional risk.
    for remove in ['none',*g.basket.unique()]:
        vals=[]
        for key,v in g[g.basket!=remove].groupby('sample'):
            w=v.w/v.w.abs().sum()
            assert abs(w.sum())<1e-8
            vals.append((w*v.ret).sum()-COST)
        observations.append([remove,np.mean(vals)])
    z=pd.DataFrame(observations,columns=['omitted_pair','net'])
    save('extra_attribution',z,verify)
    print(z.round(5).to_string(index=False))
    print(len(trades),'positions checked;',trades.ticker.nunique(),'issuers traded')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    check(p.parse_args().verify)
