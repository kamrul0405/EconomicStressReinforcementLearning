"""Visualise benchmark contrasts and sensitivity intervals."""
import argparse
import csv
from pathlib import Path
import tempfile
import numpy as np
from extension_figure import plt, save, BLUE, TEAL, RUST, GRID, ROOT

DEST=ROOT/"figures/decision_audit"
def read(name):
    with (ROOT/"results/decision_audit"/name).open() as f:
        return list(csv.DictReader(f))

def draw(dest):
    d=read("contrasts.csv")
    u=read("uncertainty.csv")
    cases=["nominal","price_disparity","capital_cut","demand_shift"]
    labs=["Nominal","Price disparity","Capital cut","Demand shift"]
    fig,ax=plt.subplots(1,2,figsize=(8.3,4.0))
    fig.subplots_adjust(left=.15,right=.98,bottom=.22,top=.75,wspace=.75)
    for met,sign,c,mark,name,offset in [
        ("coverage_pp",1,TEAL,"o","Coverage",-.18),
        ("gap_pp",-1,BLUE,"s","Gap reduction",0),
        ("minimum_pp",1,RUST,"^","Minimum access",.18)
    ]:
        rows=[next(r for r in d if r["scenario"]==case and r["method"]=="minimum" and r["reference"]=="lp_minimum" and r["metric"]==met) for case in cases]
        vals=sign*np.array([float(r["mean"]) for r in rows])
        lim=sign*np.array([[float(r["seed_lo"]),float(r["seed_hi"])] for r in rows])
        ax[0].errorbar(vals,np.arange(4)+offset,xerr=[vals-lim.min(1),lim.max(1)-vals],fmt=mark,color=c,capsize=2,ms=4,lw=1,label=name)
    ax[0].set_yticks(range(4),labs);ax[0].invert_yaxis()
    ax[0].set_xlabel("PPO benefit vs one-step LP (pp)")
    ax[0].set_title("a  Fresh synthetic scenarios",loc="left",fontsize=10,color=TEAL,weight="bold")
    ax[0].legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2)
    rows=[r for r in u if r["modality"]=="MRI" and r["stock"]=="pressure_ranked" and r["method_vs_range"]=="minimum" and r["metric"] in ("coverage_pp","gap_pp","minimum_pp")]
    rows=sorted(rows,key=lambda r:["coverage_pp","gap_pp","minimum_pp"].index(r["metric"]))
    for i,r in enumerate(rows):
        sign=-1 if r["metric"]=="gap_pp" else 1
        v=sign*float(r["mean"])
        for j,(a,b,c,lab) in enumerate([("conditional_t_lo","conditional_t_hi",BLUE,"Conditional seed t"),("crossed_boot_lo","crossed_boot_hi",RUST,"Crossed bootstrap")]):
            lo,hi=sorted([sign*float(r[a]),sign*float(r[b])])
            ax[1].plot([lo,hi],[i+(-.10 if j==0 else .10)]*2,color=c,lw=2,solid_capstyle="round",label=lab if i==0 else None)
            ax[1].plot(v,i+(-.10 if j==0 else .10),"o",color=c,ms=3)
    ax[1].set_yticks(range(3),["Coverage","Gap reduction","Minimum access"]);ax[1].invert_yaxis()
    ax[1].set_xlabel("Benefit of minimum reward (pp)")
    ax[1].set_title("b  MRI pressure-ranked replay",loc="left",fontsize=10,color=TEAL,weight="bold")
    ax[1].legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.17))
    for a in ax:
        a.axvline(0,color="#80909B",lw=.8);a.grid(axis="x",color=GRID,lw=.5);a.tick_params(length=0,pad=3)
    fig.text(.055,.94,"A stronger benchmark and inference sensitivity",fontsize=16,weight="bold")
    fig.text(.055,.85,"Frozen actors; 256 new paired paths per scenario. No test-set tuning.",fontsize=9)
    fig.text(.055,.015,"a: paired five-seed t intervals, conditional on shocks. b: paired seed and shock resampling; fixed overlapping panels.",fontsize=7)
    save(fig,dest,"decision_audit")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");args=p.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for ext in ["pdf","svg","png"]:
                f=Path(d)/("decision_audit."+ext)
                if not f.stat().st_size:raise ValueError("Empty decision audit figure")
                print(f"Decision audit {ext}: {'exact' if f.read_bytes()==(DEST/f.name).read_bytes() else 'renderer differs'}")
    else:draw(DEST)
