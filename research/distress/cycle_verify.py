"""Offline checks using only published summaries. Run from research/distress."""
from cycle import pd, OUT, np, interval, split
from cycle_interest import summary,changes


def verify():
    d = pd.read_csv(OUT/"paired_dates.csv")
    paired = pd.read_csv(OUT/"paired.csv").set_index(["groups","rule","period","test"])
    assert len(d)==200 and not d.duplicated(["groups","rule","entry"]).any()
    for (g,k),t in d.groupby(["groups","rule"]):
        a = t.sort_values("entry").copy()
        a["exit"]=pd.read_csv(OUT/"strategy.csv").exit.to_numpy()
        assert a.entry.tolist()==pd.read_csv(OUT/"strategy.csv").entry.tolist()
        assert (a.rate>=3).sum()==16 and (a.rate.tail(16)>=3).all()
        np.testing.assert_allclose(a.within-a.net,a.difference,atol=1e-8)
        for s,h in split(a).items():
            for b in ("within","net","difference"):
                row = paired.loc[(g,k,s,b)]
                assert len(h)==row.n
                np.testing.assert_allclose([row.estimate,row.low,row.high],
                                           4*np.r_[h[b].mean(),interval(h[b])],atol=1e-8)
    s=pd.read_csv(OUT/"strategy.csv")
    np.testing.assert_allclose(s.gross-s.net,.45)
    np.testing.assert_allclose(s.gross-s.stress,1.125)
    x=pd.read_csv(OUT/"comparison.csv").query("rule=='quality'").set_index("period")
    for period,q in split(s).items():
        r=x.loc[period]
        np.testing.assert_allclose([4*q.net.mean(),q.change.mean()],[r.net,r.forward_gap])
        assert q.change.count()==r.forward_n
    pd.testing.assert_frame_equal(summary(changes(pd.read_csv(OUT/"interest_facts.csv"))),
                                  pd.read_csv(OUT/"interest.csv"),check_dtype=False)
    m=pd.read_csv("hospital_cycle/persistence.csv")
    assert m.n.sum()==1556
    np.testing.assert_allclose(m.n*m.deficit,[71,14,602,174],atol=1e-5)
    print("Matched portfolios, intervals, margin follow-up, annual interest bridge and hospital counts reconcile.")


if __name__=="__main__":verify()
