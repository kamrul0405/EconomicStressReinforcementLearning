"""Test one restricted alternative: defer whole month-six orders to month 24.
The only top-up allowed is the amount the four-delay case already required.
"""
from cycle_funding import BASE, OUT, cash_paths, minimum_cash, pd, np, argparse
from network_gate import path


def run():
    s=pd.read_csv(BASE).query("aligned==1 and delay==6 and correlation==0 and capex==4 and line==436 and divisions==4 and review==6 and preauth==1")
    rows=[]
    for a in [.03,.06,.09]:
        def topup(r):
            return max(0.,max(minimum_cash(f,261.6,a) for f in cash_paths(r))-174.4)
        cap=topup(next(s[s.late==4].itertuples()))
        for r in s.itertuples():
            initial=topup(r)
            orders=dict(tuple(map(int,p.split(":"))) for p in r.schedule.split(";"))
            unit=sum(weight*np.diff(path(6,late)-path(24,late),prepend=0)@(1.12**(-np.arange(145)/12)) for late,weight in enumerate([.8,.2]))
            assert unit>0
            for j in range(orders.get(6,0)+1):
                order=orders.copy()
                order[6]=order.get(6,0)-j
                order[24]=order.get(24,0)+j
                plan=";".join(f"{k}:{v}" for k,v in sorted(order.items()) if v>0)
                assert sum(order.values())==100
                needed=topup(r._replace(schedule=plan))
                if needed<=cap+1e-8:break
            feasible=needed<=cap+1e-8
            rows.append([a,r.late,r.probability,initial,cap,feasible,j,plan,needed,j*unit,r.value-j*unit])
    return pd.DataFrame(rows,columns="rate late weight initial_need limit feasible deferred schedule new_need pv_cost new_pv".split())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--verify",action="store_true")
    d=run()
    p=OUT/"pacing.csv"
    if cli.parse_args().verify:pd.testing.assert_frame_equal(d,pd.read_csv(p),check_dtype=False,atol=1e-8)
    else:d.to_csv(p,index=False,float_format="%.12g")
    print(d.round(4).to_string(index=False))
    for rate,t in d.groupby("rate"):
        if t.feasible.all():print(rate,t.weight@t.pv_cost,t.weight@t.new_pv,t.new_need.max())