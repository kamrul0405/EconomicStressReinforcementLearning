"""Post-hoc controls on the same dates. Not a fresh portfolio search."""
from cycle_matched import matched
from cycle import load, split, Path, pd, np, OUT, interval
import argparse


def diagnostics(root):
    b = pd.read_csv(root/"results/market/benchmark.csv").pivot(index="entry",columns="ticker",values="ret")
    y = load(root)
    assert y[["cash","chg","mom","sales","level","ret","delay"]].notna().all().all()
    # The same issuer set drives all controls.
    sets={}
    for key in ("chg","quality","cash","mom","sales","level"):
        if key=="cash":
            u=y.copy()
            u["quality"]=u.cash
            sets[key]=matched(u,"quality")
        else:sets[key]=matched(y,key)
    rows=[]
    for name,part in split(sets["chg"]).items():
        r = b.loc[part.index]
        assert len(part)==len(r) and r.notna().all().all()
        X = np.column_stack((np.ones(len(r)),100*r.SPY,100*(r.XLV-r.SPY)))
        for book in ("within","net","difference"):
            base = part[book]
            beta = np.linalg.lstsq(X,base,rcond=None)[0]
            for key,d in sets.items():
                v = d.loc[part.index,book]
                diff = base-v
                lo,hi = interval(diff)
                rows.append([name,book,key,len(r),4*v.mean(),4*diff.mean(),4*lo,4*hi,
                            4*beta[0],*beta[1:],4*base.drop(base.idxmax()).mean(),
                            4*(base.mean()-.675) if book!="difference" else 4*base.mean()])
    return pd.DataFrame(rows,columns=("period book comparison dates comparator_net advantage low high "
        "base_intercept spy_beta healthcare_beta base_drop_best base_stress").split())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    d=diagnostics(args.root)
    path=OUT/"controls.csv"
    if args.verify:pd.testing.assert_frame_equal(d,pd.read_csv(path),check_dtype=False,atol=1e-8,rtol=1e-8)
    else:d.to_csv(path,index=False,float_format="%.12g")
