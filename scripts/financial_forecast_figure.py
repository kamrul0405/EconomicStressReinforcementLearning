"""Rebuild forecast, cash-allocation and guidance graphics from first-vintage evidence."""
import argparse,csv,tempfile,sys
from pathlib import Path
import numpy as np
from extension_figure import plt,save,TEAL,BLUE,RUST,GRID,ROOT
sys.path.insert(0,str(ROOT))
DEST=ROOT/"figures/financial_forecast"
OUT=ROOT/"results/financial_forecast"

def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def draw(dest):
    data=read("nowcasts.csv");future=read("locked_2026Q4.csv");cash=read("reported_cash_allocation_ytd.csv");guide=read("guidance_cash_bridge.csv")
    fig,axs=plt.subplots(2,2,figsize=(8.4,6.5))
    fig.subplots_adjust(left=.12,right=.98,top=.84,bottom=.11,hspace=.72,wspace=.53)
    labels=["25 Q1","Q2","Q3","Q4","26 Q1","Q2","Q3","Q4*"]
    methods=["seasonal","growth_momentum","footprint_bridge"];names=["Seasonal","Growth trend","Footprint bridge"];cols=["#83919A",BLUE,TEAL]
    for ax,metric,title in zip(axs[0],["revenue","adj_ebitda"],["a  Reported revenue backcheck","b  Adjusted EBITDA backcheck"]):
        actual=[r for r in data if r["metric"]==metric and r["method"]=="seasonal"]
        ax.plot(np.arange(7),[float(r["actual_usd_m"]) for r in actual],color="#162E40",marker="o",ms=3,lw=1.7,label="Reported")
        for method,name,col in zip(methods,names,cols):
            a=[r for r in data if r["metric"]==metric and r["method"]==method]
            nxt=float(next(r["forecast_usd_m"] for r in future if r["method"]==method and r["metric"]==metric))
            y=[float(r["forecast_usd_m"]) for r in a]
            ax.plot(np.arange(7),y,color=col,lw=1.3,ls="--",label=name)
            ax.plot([6,7],[y[-1],nxt],color=col,lw=.8,ls=":")
            ax.scatter([7],[nxt],facecolors="white",edgecolors=col,s=18,zorder=4)
        ax.axvspan(6.6,7.4,color="#E8EEF2",zorder=-3)
        ax.set_xticks(np.arange(8),labels,fontsize=7)
        ax.set_ylabel("USD million");ax.set_title(title,loc="left",fontsize=10,color=TEAL,weight="bold")
    axs[0,0].legend(frameon=False,fontsize=6.5,ncol=2,loc="upper left")
    a=axs[1,0];quarters=["2024Q4","2025Q4","2025Q3","2026Q3"]
    z=[next(r for r in cash if r["quarter"]==q) for q in quarters];x=np.arange(4)
    for k,(field,name,col) in enumerate([("ocf_usd_m","Operating cash",TEAL),("cash_ppe_usd_m","Cash capex",BLUE),("cash_acquisitions_usd_m","Cash acquisitions",RUST)]):
        a.bar(x+(k-1)*.22,[float(r[field]) for r in z],.22,label=name,color=col)
    a.set_xticks(x,["FY24","FY25","9M25","9M26"]);a.set_ylabel("USD million")
    a.set_title("c  Reported cash and deployment",loc="left",fontsize=10,color=TEAL,weight="bold")
    a.set_ylim(0,365);a.legend(frameon=False,fontsize=6.5,loc="upper left",ncol=3)
    a=axs[1,1]
    for k,year in enumerate([2024,2025,2026]):
        y=[r for r in guide if int(r["target_fy"])==year]
        xx=np.arange(4)+4.7*k
        a.plot(xx,[float(r["fcf_guidance_midpoint"]) for r in y],color=TEAL,marker="o",ms=2.8,lw=1.2,label="Management midpoint" if k==0 else None)
        a.plot(xx,[float(r["fcf_component_bridge"]) for r in y],color=BLUE,marker="s",ms=2.8,lw=1.2,ls="--",label="Component bridge" if k==0 else None)
        if year<2026:a.hlines(float(y[0]["actual_fcf"]),xx[0],xx[-1],color=RUST,lw=1.7,label="Actual" if k==0 else None)
    a.set_xticks([1.5,6.2,10.9],["FY24","FY25","FY26*"]);a.set_ylabel("Imaging-segment FCF (USD m)")
    a.set_title("d  Guidance vintages and outcomes",loc="left",fontsize=10,color=TEAL,weight="bold")
    a.legend(frameon=False,fontsize=6.5,loc="upper left")
    for ax in axs.flat:ax.grid(axis="y",color=GRID,lw=.4);ax.set_axisbelow(True)
    fig.text(.045,.95,"From activity to financial underwriting",fontsize=15,weight="bold")
    fig.text(.045,.897,"SEC public releases, cutoff at previous filing date. Forecasts are retrospective until the locked Q4 2026 test.",fontsize=8.2)
    fig.text(.045,.018,"* Q4/FY2026 results not yet released at 29 Dec 2026. FCF in d is management-defined, not consolidated free cash flow.",fontsize=7)
    save(fig,dest,"forecast")
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);draw(d)
            for ext in ("pdf","png","svg"):
                fp=d/f"forecast.{ext}";assert fp.stat().st_size
                print("Forecast figure",ext,"exact" if fp.read_bytes()==(DEST/fp.name).read_bytes() else "renderer differs")
    else:draw(DEST)
if __name__=="__main__":main()
