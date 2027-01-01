"""Sector rotation test. Run in research/distress. No fit to returns."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("results/cycle")
PAIRS = [Path("results/market"), Path("results/market_challenge")]
RULES = ["quality", "chg", "sales", "mom", "level"]


def load(root):
    x = pd.concat([pd.read_csv(root / p / "snapshots.csv") for p in PAIRS], ignore_index=True)
    r = pd.read_csv(root / PAIRS[1] / "rates.csv")
    assert (r.observation_date <= r.cut).all()
    x = x.merge(r, on="cut", validate="m:1")
    assert (x.filed <= x.cut).all() and (x.cut < x.entry).all() and (x.entry < x.exit).all()
    assert not x.duplicated(["entry", "ticker"]).any() and x.entry.nunique() == 50
    x = x[(x.above5 == 1) & (x.ticker != "DHR")].copy()
    x["quality"] = np.minimum(x.cash, x.chg)
    x["spend"] = 100*x.capex/x.revenue
    # Keep targets out of the portfolio sort. Date matching allows 53-week years.
    f = pd.concat([pd.read_csv(root / p / "features.csv") for p in PAIRS], ignore_index=True)
    f = f[["ticker","period","level","filed"]].rename(columns={"period":"end","level":"future","filed":"available"})
    f["end_time"] = pd.to_datetime(f.end)
    x["target_time"] = pd.to_datetime(x.period) + pd.Timedelta(days=365)
    y = pd.merge_asof(x.sort_values("target_time"), f.sort_values("end_time"),
                      left_on="target_time", right_on="end_time", by="ticker",
                      direction="nearest", tolerance=pd.Timedelta(days=15))
    gap = (pd.to_datetime(y.end) - pd.to_datetime(y.period)).dt.days
    ok = gap.between(350,380) & (y.available > y.entry)
    y["change"] = (y.future-y.level).where(ok)
    return y


def sectors(y):
    g = y.groupby(["entry","basket"])
    m = g[RULES].median().join(g[["ret","delay","change","spend"]].mean())
    m["growth_change"] = y[y.sales>0].groupby(["entry","basket"]).change.mean()
    m["n"] = g.size()
    m["ntarget"] = g.change.count()
    m["rate"] = g.DGS3MO.first()
    m["exit"] = g.exit.first()
    assert (g.DGS3MO.nunique()==1).all()
    return m[m.n>=3].reset_index()


def portfolio(m, rule):
    t = m.dropna(subset=[rule]).sort_values(["entry", rule, "basket"]).copy()
    g = t.groupby("entry")
    assert g.size().min() >= 4 and len(g) == 50
    assert t[["ret","delay"]].notna().all().all()
    hi, lo = g.tail(2), g.head(2)
    assert not set(hi.index) & set(lo.index)
    fields = ["ret","delay","sales","spend","change","growth_change","level"]
    def average(s):
        a = s.groupby("entry")[fields]
        return a.mean().where(a.count()==2)
    a, b = average(hi), average(lo)
    z = pd.DataFrame(index=a.index)
    z["exit"] = g.exit.first()
    z["rate"] = g.rate.first()
    z["gross"] = 50*(a.ret-b.ret)
    z["net"] = z.gross-.45
    z["stress"] = z.gross-1.125
    z["delayed"] = 50*(a.delay-b.delay)-.45
    z["leader_vs_all"] = 100*(a.ret-g.ret.mean())
    for key in fields[2:]:
        z[key] = a[key]-b[key]
    z["selected"] = pd.concat([hi,lo]).groupby("entry").n.sum()
    z["targets"] = pd.concat([hi,lo]).groupby("entry").ntarget.sum()
    return z


def interval(x, block=4):
    a = x.dropna().to_numpy()
    if len(a) < 4:
        return [np.nan, np.nan]
    i = np.random.default_rng(731).integers(0,len(a),(10000,(len(a)+block-1)//block,1))
    j = ((i+np.arange(block))%len(a)).reshape(len(i),-1)[:,:len(a)]
    return np.quantile(a[j].mean(1), [.025,.975])


def split(z):
    return dict(full=z, early=z[z.exit<"2021"], later=z[z.exit>="2021"],
                high=z[z.rate>=3], low=z[z.rate<3])


def summarize(z):
    lo, hi = interval(z.net)
    left, right = interval(z.change)
    return dict(n=len(z), net=4*z.net.mean(), lower=4*lo, upper=4*hi,
                gross=4*z.gross.mean(), stress=4*z.stress.mean(),
                delayed=4*z.delayed.mean(), win_pct=100*(z.net>0).mean(),
                long_excess_gross=4*z.leader_vs_all.mean(),
                sales_gap=z.sales.mean(), capex_gap=z.spend.mean(), margin_gap=z.level.mean(),
                forward_n=z.change.count(), forward_gap=z.change.mean(),
                forward_low=left, forward_high=right,
                growing_n=z.growth_change.count(), growing_gap=z.growth_change.mean(),
                selected=z.selected.sum(), targets=z.targets.sum())


def calculate(root):
    y = load(root)
    m = sectors(y)
    print(len(y), "screened rows;", y.ticker.nunique(), "issuers;", len(m), "basket-quarters")
    rows, drops = [], []
    for rule in RULES:
        z = portfolio(m, rule)
        for name,d in split(z).items():
            rows.append(dict(rule=rule,period=name,**summarize(d)))
    for basket in sorted(m.basket.unique()):
        z = portfolio(m[m.basket!=basket],"quality")
        for name,d in split(z).items():
            drops.append(dict(omit=basket,period=name,net=4*d.net.mean(),forward=d.change.mean()))
    # No trading inputs are released. This table lets readers recheck the economics separately.
    a = portfolio(m,"quality")
    mcopy = m.copy()
    mcopy[["change","growth_change","ntarget"]] = 0
    assert portfolio(mcopy,"quality").net.equals(a.net)
    return {"comparison":pd.DataFrame(rows),"drop_group":pd.DataFrame(drops),
            "strategy":a.reset_index()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for name, frame in calculate(args.root).items():
        target = OUT / (name+".csv")
        if args.verify:
            pd.testing.assert_frame_equal(frame,pd.read_csv(target),check_dtype=False,atol=1e-8,rtol=1e-8)
        else:
            frame.to_csv(target,index=False,float_format="%.12g")
