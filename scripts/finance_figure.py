"""Financial transfer: RadNet disclosures and hypothetical investment outcomes."""
import argparse,csv,tempfile
from pathlib import Path
import numpy as np
from extension_figure import plt,save,TEAL,BLUE,RUST,GRID,ROOT
DEST=ROOT/"figures/finance"
def read(path):
    with (ROOT/path).open() as f:return list(csv.DictReader(f))

def draw(dest):
    data=read("data/radnet_quarterly.csv")
    finance=read("data/radnet_financial_context.csv")
    summary=read("results/finance/summary.csv")
    sensitivity=read("results/finance/sensitivity.csv")
    methods=["financial_ppo","balanced_ppo","financial_lp","priority"]
    labels=["Finance PPO","Balanced PPO","Finance LP","Priority"]
    colors=[TEAL,BLUE,RUST,"#718090"]
    fig,axs=plt.subplots(2,2,figsize=(8.4,6.2))
    fig.subplots_adjust(left=.14,right=.98,top=.85,bottom=.14,hspace=.66,wspace=.62)
    a=axs[0,0]
    for name,c in zip(("MRI","CT","Ultrasound","Mammography"),colors):
        x=np.array([float(r[name]) for r in data]);a.plot(np.arange(len(x)),x/x[:4].mean(),color=c,marker="o",ms=2.6,lw=1.2,label=name)
    a.axvline(3.5,color="#80909B",lw=.8,ls="--");a.axvspan(7.5,10.5,color="#E8EEF2",zorder=-3)
    a.set_xticks([1.5,5.5,9],["2024","2025","2026 Q1-Q3"]);a.set_ylabel("Procedures (2024 mean = 1)")
    a.legend(fontsize=7,frameon=False,ncol=2,loc="upper left")
    a.set_title("a  Disclosed modality volumes",loc="left",fontsize=10,color=TEAL,weight="bold")
    a=axs[0,1]
    rev=np.array([float(r["imaging_segment_revenue_usd_m"]) for r in finance])
    for i,(key,lab,col) in enumerate([("adjusted_ebitda_usd_m","Adj. EBITDA",TEAL),("management_capex_usd_m","Capex",BLUE),("management_fcf_usd_m","FCF",RUST)]):
        vals=100*np.array([float(r[key]) for r in finance])/rev
        a.plot([0,1],vals,color=col,marker="o",lw=1.5,ms=4,label=lab)
        a.text(0,vals[0]+.35,f"{vals[0]:.1f}%",color=col,fontsize=8,ha="center")
        a.text(1,vals[1]+.35,f"{vals[1]:.1f}%",color=col,fontsize=8,ha="center")
    a.set_xticks([0,1],["FY2024","FY2025"]);a.set_xlim(-.23,1.23);a.set_ylim(0,17.5)
    a.set_ylabel("Share of segment revenue (%)")
    a.set_title("b  Disclosed financial ratios",loc="left",fontsize=10,color=TEAL,weight="bold")
    a.legend(frameon=False,fontsize=7,loc="lower center",ncol=3)
    a=axs[1,0];case="RadNet 2025Q2-2026Q3"
    def val(case,method,metric):return float(next(r["mean"] for r in summary if r["case"]==case and r["method"]==method and r["metric"]==metric))
    for j,(method,lab,col) in enumerate(zip(methods,labels,colors)):
        x=val(case,method,"minimum_pp");y=val(case,method,"npv");a.scatter(x,y,color=col,s=36,marker=["o","s","D","^"][j],label=lab)
    a.set_xlabel("Minimum service-type fulfilment (%)");a.set_ylabel("Six-quarter NPV (capital units)")
    a.axhline(0,c="#80909B",lw=.8);a.set_title("c  Historical workload replay",loc="left",fontsize=10,color=TEAL,weight="bold")
    a=axs[1,1]
    for j,(method,lab,col) in enumerate(zip(methods,labels,colors)):
        rows=[r for r in sensitivity if r["case"]=="base" and r["method"]==method and float(r["discount"])==.08]
        a.plot([float(r["contribution"]) for r in rows],[float(r["mean_npv"]) for r in rows],color=col,lw=1.5,marker=["o","s","D","^"][j],ms=3,label=lab)
    a.axhline(0,c="#80909B",lw=.8);a.set_xlabel("Assumed contribution per weighted visit");a.set_ylabel("20-quarter NPV (capital units)")
    a.set_title("d  Contribution hurdle at 8% discount",loc="left",fontsize=10,color=TEAL,weight="bold")
    for a in axs.flat:a.grid(axis="y",color=GRID,lw=.5)
    handles,labels=axs[1,1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.04),frameon=False,ncol=4,fontsize=8)
    fig.text(.05,.955,"From public-system access to private capital returns",fontsize=15,weight="bold")
    fig.text(.05,.9,"RadNet disclosures inform workload and payment-mix scenarios; simulated returns are not company forecasts.",fontsize=8.5)
    fig.text(.05,.012,"a,b: observed SEC disclosures. c,d: hypothetical capacity, equipment costs and contribution; no terminal value.",fontsize=7)
    save(fig,dest,"finance")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for ext in ("pdf","png","svg"):
                f=Path(d)/("finance."+ext);assert f.stat().st_size
                print("Finance figure",ext,"exact" if f.read_bytes()==(DEST/f.name).read_bytes() else "renderer differs")
    else:draw(DEST)

