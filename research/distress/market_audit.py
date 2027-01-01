"""Independent holdings ledger; screen for large vendor adjustment discontinuities."""
from market_panel import *
from market_challenge import ADD
def main():
    warnings=[]
    for t in [*ALL,*ADD]:
        if t in ['SEM','TECH']:continue
        p=prices(t)
        k=(p.price/p.closing).pct_change()
        for date,v in k[k.abs()>.035].items():
            if str(date.date())>'2014-03-31':warnings.append([t,date.date(),v])
    pd.DataFrame(warnings,columns=['ticker','date','adjustment_move']).to_csv(O/'price_review.csv',index=False)
    trade=pd.concat([pd.read_csv(O/'holdings.csv'),pd.read_csv(O/'challenge_trades.csv').assign(sample='challenge')])
    check={}
    for ticker,g in trade.groupby('ticker'):
        z=prices(ticker)
        for r in g.itertuples():
            assert r.filed<r.entry<r.exit
            ratios=z.price.loc[r.entry:r.exit].pct_change().dropna()
            pnl=((1+ratios).prod()-1)*r.w
            assert abs(pnl-r.pnl)<1e-9
            key=(r.sample.replace('primary','original'),r.entry)
            check[key]=check.get(key,0)+pnl
    d=pd.read_csv(O/'leg_detail.csv')
    for r in d.itertuples():
        assert abs(check[r.sample,r.entry]-r.gross)<1e-9
    print('Validated',len(trade),'equity positions against daily returns,',len(check),'sample-quarter totals; review',warnings)
if __name__=='__main__':main()
