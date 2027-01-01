"""Fixed rollout: how much extra equity must be available for interest carry?
Not a levered valuation. All money is in USD millions.
"""
from itertools import product
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from network_gate import path

OUT=Path("results/cycle")
BASE=Path("results/network/approval_states.csv")


def cash_paths(row):
    orders=dict(tuple(map(int,p.split(":"))) for p in row.schedule.split(";"))
    n=row.divisions
    assert sum(orders.values())==n*25
    first=orders.pop(0)
    counts=first*row.late/n
    start=(first-counts)*path(0,0)+counts*path(0,1)
    # Every follow-on signing month can open on time or six months late.
    # The minimum balance is concave in cash flows: extremes suffice even
    # if contemporaneous orders can split between these two opening dates.
    for flags in product([0,1],repeat=len(orders)):
        total=start.copy()
        for (t,number),flag in zip(orders.items(),flags):
            total+=number*path(t,flag)
        yield np.diff(total,prepend=0)


def minimum_cash(flows,line,annual):
    factor=(1+annual)**(1/12)
    # Work backwards from the last month. A nonnegative balance earns zero.
    need=-line
    for flow in flows[::-1]:
        diff=need-flow
        need=max(-line,diff if diff>=0 else diff/factor)
    return max(0.,need)


def replay(flows,equity,annual):
    balance=equity
    worst=0.
    for v in flows:
        balance+=min(balance,0.)*((1+annual)**(1/12)-1)+v
        worst=max(worst,-balance)
    return worst


def calculate():
    s=pd.read_csv(BASE).query("aligned==1 and delay==6 and correlation==0 and capex==4 and line==436")
    rows=[]
    for n,review,preauth in [(1,6,0),(4,6,1),(4,9,1),(4,10,1),(4,12,1)]:
        a=s[(s.divisions==n)&(s.review==review)&(s.preauth==preauth)]
        assert len(a)==n+1
        paths=[(r.late,x) for r in a.itertuples() for x in cash_paths(r)]
        np.testing.assert_allclose(max(-v.cumsum().min() for k,v in paths),a.peak.max(),atol=1e-7)
        for equity_share in [.25,.40,.60]:
            cash=109*n*equity_share
            line=109*n-cash
            for annual in [0,.03,.06,.09]:
                req=[minimum_cash(v,line,annual) for k,v in paths]
                top=max(cash,max(req))
                used=[replay(v,top,annual) for k,v in paths]
                assert max(used)<=line+1e-7
                if top>cash:
                    assert max(replay(v,top-.00001,annual) for k,v in paths)>line
                else:assert annual==0 or max(used)<=line+1e-7
                orig=max(replay(v,cash,annual) for k,v in paths)
                mult=4/n
                rows.append([n,review,preauth,equity_share,annual,cash*mult,line*mult,
                            len(paths),max(0,orig-line)*mult,(top-cash)*mult,paths[np.argmax(req)][0]])
    return pd.DataFrame(rows,columns=("regions review preauth equity_share effective_rate equity facility "
                                       "path_count extra_debt_capacity extra_equity worst_late").split())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    v=p.parse_args().verify
    d=calculate()
    target=OUT/"funding.csv"
    if v:pd.testing.assert_frame_equal(d,pd.read_csv(target),check_dtype=False,atol=1e-8)
    else:d.to_csv(target,index=False,float_format="%.12g")
    print(d.query("equity_share==0.4").round(4).to_string(index=False))
