"""Audit interest cash effects on growing issuers using US GAAP annual filings.
Raw companyfacts snapshots are optional; --verify uses the extracted fact keys.
"""
from pathlib import Path
import gzip, json, argparse
import pandas as pd
import numpy as np
from cycle import PAIRS, OUT

TAGS = ["InterestPaidNet","InterestPaid"]


def annual():
    q = pd.concat([pd.read_csv(p/"ytd_audit.csv") for p in PAIRS],ignore_index=True)
    f = q[q.q==4].sort_values(["ticker","end"]).copy()
    # Same correction as network_cash, accession and total per RDNT's 2012 10-K.
    f.loc[f.accession=="0001019687-13-000862","sales"] = 647153000
    assert not f.duplicated(["ticker","end"]).any()
    return f


def extract(root):
    rows = []
    for ticker,d in annual().groupby("ticker"):
        files = [root/"data"/s/(ticker+".json.gz") for s in ["wider_healthcare","market_cache"]]
        path = next(p for p in files if p.is_file())
        fs = json.load(gzip.open(path,"rt"))["facts"]["us-gaap"]
        keys = set(zip(d.accession,d.start,d.end,d.filed))
        for tag in TAGS:
            for a in fs.get(tag,{}).get("units",{}).get("USD",[]):
                k = (a["accn"],a.get("start"),a["end"],a["filed"])
                if k in keys and a["form"]=="10-K" and a["val"]>=0:
                    rows.append([ticker,*k,tag,a["val"]])
    a = pd.DataFrame(rows,columns="ticker accession start end filed tag paid".split()).drop_duplicates()
    a = a[~a.duplicated(["ticker","end","tag"],keep=False)]
    return a.sort_values(["ticker","end","tag"]).reset_index(drop=True)


def changes(a):
    d = annual()
    tags = a.pivot(index=["ticker","end"],columns="tag",values="paid")
    d = d.join(tags,on=["ticker","end"])
    old = d.groupby("ticker").shift(1)
    gap = (pd.to_datetime(d.end)-pd.to_datetime(old.end)).dt.days
    ok = gap.between(350,380) & (d.sales>old.sales) & (d.filed>old.filed)
    # Never let a tag change masquerade as an interest shock.
    d["term"] = np.select([(d[t].notna() & old[t].notna()) for t in TAGS],TAGS,default="missing")
    d["interest"] = sum(((d[t]/d.sales-old[t]/old.sales).fillna(0)*(d.term==t)) for t in TAGS)*100
    d["change"] = 100*((d.ocf-d.spend)/d.sales-(old.ocf-old.spend)/old.sales)
    d["bridge"] = d.change+d.interest
    d["stable"] = (d.sales_tag==old.sales_tag)&(d.spend_tag==old.spend_tag)&(d.ocf_tag==old.ocf_tag)
    rates = pd.read_csv(PAIRS[1]/"rates.csv")
    d = pd.merge_asof(d[ok].sort_values("end").assign(ts=lambda h:pd.to_datetime(h.end)),
                      rates.assign(ts=pd.to_datetime(rates.cut)),on="ts",direction="backward")
    return d.dropna(subset=["DGS3MO"])


def summary(d):
    d = d.copy()
    d["care"] = d.basket.isin(["hospitals","provider_services_diagnostics","rep_care"])
    rows=[]
    for sample,sub in [("all",d),("same_tags",d[d.stable]),("care",d[d.care]),("others",d[~d.care])]:
        for label,t in [("all",sub),("high",sub[sub.DGS3MO>=3]),("low",sub[sub.DGS3MO<3])]:
            f = t[t.term!="missing"]
            rows.append([sample,label,len(t),len(f),f.ticker.nunique(),f.interest.median(),
                        (f.interest>0).sum(),(f.change>0).sum(),
                        ((f.change>0)&(f.bridge<=0)).sum(),((f.change<=0)&(f.bridge>0)).sum(),
                        f.change.median(),f.bridge.median()])
    return pd.DataFrame(rows,columns=("sample period eligible matched firms median_interest_change "
                        "interest_up improved lost_improvement recovered_improvement median_change median_bridge").split())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",type=Path,help="distress folder containing original annual SEC caches")
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    dest=OUT/"interest_facts.csv"
    if args.extract:
        facts=extract(args.extract)
        if args.verify:pd.testing.assert_frame_equal(facts,pd.read_csv(dest),check_dtype=False)
        else:facts.to_csv(dest,index=False)
    result=summary(changes(pd.read_csv(dest)))
    dest=OUT/"interest.csv"
    if args.verify:pd.testing.assert_frame_equal(result,pd.read_csv(dest),check_dtype=False)
    else:result.to_csv(dest,index=False)
    print(result.round(3).to_string(index=False))
