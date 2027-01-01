"""Is the funding peak caused by the opening shock or the response to it?"""
from cycle_funding import BASE, OUT, cash_paths, minimum_cash, replay, pd, np, argparse


def evaluate():
    s=pd.read_csv(BASE).query("aligned==1 and delay==6 and correlation==0 and capex==4 and line==436 and divisions==4 and review==6 and preauth==1")
    rows=[]
    for policy in s.itertuples():
        for late in range(5):
            paths=list(cash_paths(policy._replace(late=late)))
            for a in [0,.03,.06,.09]:
                req=max(minimum_cash(f,261.6,a) for f in paths)
                peak=max(replay(f,174.4,a) for f in paths)
                orders=dict(tuple(map(int,p.split(":"))) for p in policy.schedule.split(";"))
                rows.append([policy.late,late,a,policy.schedule,sum(v for k,v in orders.items() if k<=6),
                    peak, max(0.,req-174.4)])
    return pd.DataFrame(rows,columns="schedule_for actual_late rate order_month_qty signed_by_6 peak_debt extra_equity".split())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--verify",action="store_true")
    d=evaluate()
    a=d.query("schedule_for==actual_late")
    ref=pd.read_csv(OUT/"funding.csv").query("regions==4 and review==6 and equity_share==0.4")
    np.testing.assert_allclose(a.groupby("rate").extra_equity.max(),ref.extra_equity,atol=1e-8)
    path=OUT/"cross_schedule.csv"
    if cli.parse_args().verify:pd.testing.assert_frame_equal(d,pd.read_csv(path),check_dtype=False,atol=1e-8)
    else:d.to_csv(path,index=False,float_format="%.12g")
    print(d.query("rate==.06").pivot(index="schedule_for",columns="actual_late",values="extra_equity").round(3))
    print(a.query("rate==.06").to_string(index=False))