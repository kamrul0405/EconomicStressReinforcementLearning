"""Point-in-time disclosure audit; not a stock price or actual RL profit model."""
import argparse,csv,json,tempfile,datetime as dt
from pathlib import Path
import numpy as np
from .stress import write_csv
ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/"configs/financial_forecast.json").read_text())
OUT=ROOT/"results/financial_forecast"
FIELDS=["revenue","adj_ebitda","ocf","gross_ppe_cash","cash_acquisitions","ocf_less_ppe","cash_after_ppe_acquisitions"]
METHODS=["seasonal","growth_momentum","footprint_bridge"]

def load():
    with (ROOT/"data/radnet_vintage_quarterly.csv").open() as f:rows=list(csv.DictReader(f))
    q=[r["quarter"] for r in rows]
    dates=[dt.date.fromisoformat(r["filing_date"]) for r in rows]
    assert q==["2023Q4"]+[f"{y}Q{k}" for y in (2024,2025,2026) for k in range(1,5) if (y,k)!=(2026,4)]
    assert all(a<b for a,b in zip(dates,dates[1:]))
    r=np.array([float(x["group_revenue_usd_m"]) for x in rows]);e=np.array([float(x["group_adjusted_ebitda_usd_m"]) for x in rows])
    c=np.array([float(x["reported_centers"]) for x in rows])
    ytd=np.array([[float(x[k])/1000 for k in ("ocf_ytd_usd_thousands","cash_ppe_ytd_usd_thousands","cash_acquisitions_ytd_usd_thousands")] for x in rows])
    flows=np.full_like(ytd,np.nan)
    for i in range(1,len(rows)):
        flows[i]=ytd[i] if q[i].endswith("Q1") else ytd[i]-ytd[i-1]
    data=np.column_stack((r,e,flows,flows[:,0]-flows[:,1],flows[:,0]-flows[:,1]-flows[:,2]))
    return q,dates,c,data,ytd

def forecast(history,centers):
    """Only past rows, no target passed to the forecasting function."""
    t=len(history);assert t>=5 and len(centers)==t and np.isfinite(history[-4:]).all()
    base=history[-4].copy();prev=history[-1];prev_year=history[-5]
    seasonal=base.copy()
    rg=prev[0]/prev_year[0];eg=prev[1]/prev_year[1]
    momentum=np.r_[base[0]*rg,base[1]*eg,base[2:5]*rg,0.,0.]
    momentum[5]=momentum[2]-momentum[3];momentum[6]=momentum[5]-momentum[4]
    cp=centers[-1]+np.median(np.diff(centers)[-SPEC["center_change_history_quarters"]:])
    prod=history[:,0]/centers
    ratios=prod[4:]/prod[:-4]
    uplift=np.median(ratios[-SPEC["productivity_history_quarters"]:])
    revenue=cp*prod[-4]*uplift
    ebitda=revenue*(base[1]/base[0])
    ocf=revenue*(base[2]/base[0])
    recent=history[-SPEC["cash_capex_history_quarters"]:]
    capex=revenue*recent[:,3].sum()/recent[:,0].sum()
    acq=np.median(history[-SPEC["cash_acquisition_history_quarters"]:,4])
    bridge=np.array([revenue,ebitda,ocf,capex,acq,ocf-capex,ocf-capex-acq])
    return np.stack([seasonal,momentum,bridge]),cp,uplift

def score():
    q,dates,c,data,ytd=load()
    rows=[];all_pred=[];act=[];vintage=[]
    for t in range(q.index(SPEC["first_test"]),q.index(SPEC["last_test"])+1):
        assert dates[t-1]<dates[t]
        pred,cp,uplift=forecast(data[:t],c[:t]);all_pred.append(pred);act.append(data[t])
        for m,name in enumerate(METHODS):
            for k,metric in enumerate(FIELDS):rows.append([q[t],dates[t-1].isoformat(),dates[t].isoformat(),name,metric,pred[m,k],data[t,k],pred[m,k]-data[t,k]])
        vintage.append([q[t],dates[t-1].isoformat(),cp,uplift,c[t]])
    pred=np.stack(all_pred);actual=np.stack(act)
    summary=[]
    for j,m in enumerate(METHODS):
        for k,metric in enumerate(FIELDS):
            a=actual[:,k];err=pred[:,j,k]-a
            ape=(100*np.mean(np.abs(err)/a)) if np.all(a>0) and metric in ('revenue','adj_ebitda','gross_ppe_cash') else ""
            summary.append([m,metric,len(a),np.mean(np.abs(err)),np.sqrt(np.mean(err**2)),np.mean(err),ape])
    future,cp,up=forecast(data,c)
    live=[[SPEC["prospective_target"],dates[-1].isoformat(),SPEC["forecast_lock_date"],m,k,future[j,i]] for j,m in enumerate(METHODS) for i,k in enumerate(FIELDS)]
    return rows,summary,live,vintage

def guidance():
    with (ROOT/"data/radnet_vintage_guidance.csv").open() as fp:rows=list(csv.DictReader(fp))
    with (ROOT/"data/radnet_financial_context.csv").open() as fp:act={int(r["year"]):r for r in csv.DictReader(fp)}
    names=["revenue","ebitda","capex","cash_interest","management_fcf"]
    actualnames=["imaging_segment_revenue_usd_m","adjusted_ebitda_usd_m","management_capex_usd_m","cash_interest_usd_m","management_fcf_usd_m"]
    g=[];b=[]
    for r in rows:
        fy=int(r["target_fy"]);asof=r["filing_date"];v=r["vintage"];mid=[]
        for name,key in zip(names,actualnames):
            low=float(r[name+"_low_usd_m"]);hi=float(r[name+"_high_usd_m"]);m=(low+hi)/2;mid.append(m)
            actual=float(act[fy][key]) if fy in act else None
            g.append([fy,v,asof,name,low,hi,m,actual,None if actual is None else m-actual,None if actual is None else low<=actual<=hi])
        cashbridge=mid[1]-mid[2]-mid[3]
        a=float(act[fy][actualnames[-1]]) if fy in act else None
        b.append([fy,v,asof,*mid,cashbridge,a,None if a is None else mid[4]-a,None if a is None else cashbridge-a])
    return g,b

def capital():
    q,dates,c,data,ytd=load()
    rows=[]
    for i in range(1,len(q)):
        ocf,capex,acq=ytd[i]
        rows.append([q[i],dates[i].isoformat(),*ytd[i],ocf-capex,ocf-capex-acq,capex+acq,100*(capex+acq)/ocf])
    # Only latest published guidance; illustrative segment value, no actual market multiples.
    _,g=guidance();r=g[-1];rev,ebitda=r[3:5];margin=100*ebitda/rev
    val=[]
    for dm in SPEC["margin_delta_pp"]:
        ev_ebitda=rev*(margin+dm)/100
        for multiple in SPEC["illustrative_multiples"]:
            val.append([r[2],rev,margin,dm,ev_ebitda,multiple,ev_ebitda*multiple])
    return rows,val

def write(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows,s,live,v=score();g,b=guidance();capital_rows,val=capital()
    write_csv(dest/"nowcasts.csv",["target","cutoff_filing_date","actual_filing_date","method","metric","forecast_usd_m","actual_usd_m","signed_error_usd_m"],rows)
    write_csv(dest/"forecast_metrics.csv",["method","metric","n","mae_usd_m","rmse_usd_m","mean_error_usd_m","mape_pct"],s)
    write_csv(dest/"locked_2026Q4.csv",["target","cutoff_filing_date","locked_date","method","metric","forecast_usd_m"],live)
    write_csv(dest/"footprint_vintages.csv",["target","cutoff_filing_date","estimated_centers","estimated_yoy_revenue_per_center_factor","reported_centers"],v)
    write_csv(dest/"guidance_history.csv",["target_fy","vintage","filing_date","metric","low_usd_m","high_usd_m","midpoint_usd_m","actual_usd_m","midpoint_error_usd_m","inside_range"],g)
    write_csv(dest/"guidance_cash_bridge.csv",["target_fy","vintage","filing_date","revenue_midpoint","ebitda_midpoint","capex_midpoint","interest_midpoint","fcf_guidance_midpoint","fcf_component_bridge","actual_fcf","guidance_error","bridge_error"],b)
    write_csv(dest/"reported_cash_allocation_ytd.csv",["quarter","filing_date","ocf_usd_m","cash_ppe_usd_m","cash_acquisitions_usd_m","ocf_less_ppe_usd_m","cash_after_ppe_acq_usd_m","combined_capital_cash_outflow_usd_m","combined_outflow_over_ocf_pct"],capital_rows)
    write_csv(dest/"illustrative_segment_value_sensitivity.csv",["guidance_asof","revenue_midpoint_usd_m","guidance_margin_pct","margin_delta_pp","scenario_adj_ebitda_usd_m","assumed_multiple","illustrative_segment_value_usd_m"],val)

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);write(d)
            for fp in d.glob("*.csv"):check_table(fp,OUT/fp.name)
        print("Point-in-time forecast/bridge verified")
    else:
        if (OUT/"locked_2026Q4.csv").exists():raise FileExistsError("Preserve locked forecasts")
        write(OUT);print("Point-in-time forecast complete")
if __name__=="__main__":main()
