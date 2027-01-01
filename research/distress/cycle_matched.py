"""Paired diagnostic. No outcome data are used in formation."""
import argparse
from cycle import OUT, PAIRS, Path, pd, np, load, sectors, portfolio, split, interval

BROAD = {"rep_devices":"devices", "equipment":"devices", "rep_biotech":"pharma",
         "rep_care":"services", "provider_services_diagnostics":"services"}


def matched(y,rule):
    y = y[y.groupby(["entry","basket"]).ticker.transform("size")>=3].copy()
    m = sectors(y)
    assert len(m)==y.groupby(["entry","basket"]).ngroups
    r = portfolio(m,rule)
    s = y.sort_values(["entry","basket",rule,"ticker"])
    g = s.groupby(["entry","basket"])
    n = g.ticker.transform("size")
    i = g.cumcount()
    side = np.select([i<n//3,i>=n-n//3],[-1.,1.],default=0.)
    w = side / (2*(n//3)*s.groupby("entry").basket.transform("nunique"))
    np.testing.assert_allclose(w.abs().groupby(s.entry).sum(),1)
    np.testing.assert_allclose(w.groupby([s.entry,s.basket]).sum(),0,atol=1e-10)
    r["within"] = 100*(w*s.ret).groupby(s.entry).sum()-.45
    r["difference"] = r.within-r.net
    return r


def persistence(y,root):
    # Common issuer set for level comparisons. Availability is never a trading screen.
    f = pd.concat([pd.read_csv(root/p/"features.csv") for p in PAIRS])
    f["end2"] = pd.to_datetime(f.period)
    f["level2"] = f.level
    y = y.copy()
    y["second"] = pd.to_datetime(y.period)+pd.Timedelta(days=730)
    y = pd.merge_asof(y.sort_values("second"),f[["ticker","end2","level2"]].sort_values("end2"),
                       left_on="second",right_on="end2",by="ticker",direction="nearest",
                       tolerance=pd.Timedelta(days=15))
    m = sectors(y).sort_values(["entry","quality","basket"])
    g = m.groupby("entry")
    groups = pd.concat([g.tail(2).assign(side=1),g.head(2).assign(side=-1)])
    t = y.merge(groups[["entry","basket","side"]],on=["entry","basket"],validate="m:1")
    out=[]
    for label,fields in [("one_year",["level","future"]),("two_year",["level","future","level2"])]:
        for complete in (False,True):
            z = t.dropna(subset=fields).copy()
            if complete:
                z = z[z.groupby("entry").ticker.transform("size")==z.entry.map(t.entry.value_counts())]
            z["before"] = z.level-z.chg
            z["first"] = z.future-z.level
            if "level2" in fields:z["second_change"] = z.level2-z.future
            fields2 = fields+["before","first"]+(["second_change"] if "level2" in fields else [])
            a = z.groupby(["entry","basket","side"])[fields2].mean().reset_index()
            a = a[a.groupby("entry").basket.transform("size")==4]
            pairs = a.groupby(["entry","side"])[fields2].mean()
            d = pairs.xs(1,level="side")-pairs.xs(-1,level="side")
            for k in d:
                lo,hi = interval(d[k])
                out.append([label,complete,k,len(d),d[k].mean(),lo,hi])
    return pd.DataFrame(out,columns="horizon complete metric dates gap low high".split())


def run(root):
    y = load(root)
    rows, robustness, phase, quarterly = [], [], [], []
    for groups in ("original","broad"):
        u = y.copy()
        if groups=="broad":u["basket"] = u.basket.replace(BROAD)
        for rule in ("chg","quality"):
            z = matched(u,rule)
            assert (z.rate>=3).sum()==16 and (z.rate.tail(16)>=3).all()
            quarterly.append(z[["net","within","difference","rate"]].reset_index().assign(rule=rule,groups=groups))
            for period,r in split(z).items():
                for col in ("within","net","difference"):
                    lo,hi = interval(r[col])
                    rows.append([groups,rule,period,col,len(r),4*r[col].mean(),4*lo,4*hi])
            for k in ("within","net","difference"):
                shift = np.array([np.roll(z[k].values,i) for i in range(len(z))])
                gap = 4*(shift[:,-16:].mean(1)-shift[:,:-16].mean(1))
                phase.append([groups,rule,k,gap[0],int((np.abs(gap)>=abs(gap[0])).sum()),len(gap)])
            if groups=="original":
                for field in ["basket","ticker"]:
                    for val in sorted(y[field].unique()):
                        p = matched(y[y[field]!=val],rule)
                        for period,r in split(p).items():
                            if period in ("full","high"):
                                robustness.append([rule,period,field,val,4*r.within.mean(),4*r.net.mean(),4*r.difference.mean()])
    return dict(paired=pd.DataFrame(rows,columns="groups rule period test n estimate low high".split()),
                omissions=pd.DataFrame(robustness,columns="rule period field excluded within rotation difference".split()),
                shift=pd.DataFrame(phase,columns="groups rule test gap extreme windows".split()),
                paired_dates=pd.concat(quarterly,ignore_index=True),persistence=persistence(y,root))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    for label,frame in run(args.root).items():
        dest = OUT/(label+".csv")
        if args.verify:
            pd.testing.assert_frame_equal(frame,pd.read_csv(dest),check_dtype=False,atol=1e-8,rtol=1e-8)
        else:frame.to_csv(dest,index=False,float_format="%.12g")
