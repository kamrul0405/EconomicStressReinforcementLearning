"""Publication-style GPU training curves and paired independent contrasts."""
import csv
import argparse
from pathlib import Path
import tempfile
import numpy as np
from extension_figure import plt, save, BLUE, TEAL, RUST, GRID, ROOT

DEST=ROOT/"figures/gpu_search"
def read(folder,name):
    with (ROOT/"results"/folder/name).open() as f:return list(csv.DictReader(f))

def draw(dest):
    training=read("gpu_search","training.csv")
    contrasts=read("gpu_search","contrasts.csv")
    mpc=read("mpc","contrasts.csv")
    names=["nominal","price_disparity","capital_cut","demand_shift"]
    labels=["Nominal","Price disparity","Capital cut","Demand shift"]
    fig,axes=plt.subplots(2,2,figsize=(8.1,6.3))
    fig.subplots_adjust(left=.15,right=.98,top=.85,bottom=.17,hspace=.66,wspace=.68)
    for a,w,color,title in [(axes[0,0],0,BLUE,"a  Coverage objective"),(axes[0,1],.25,TEAL,"b  Minimum-access objective")]:
        for seed in (11,12,13,14,15):
            rows=[r for r in training if int(r["seed"])==seed and float(r["weight"])==w]
            a.plot([int(r["iteration"]) for r in rows],[float(r["best_score_pp"]) for r in rows],color=color,lw=.85,alpha=.62)
        a.set_title(title,loc="left",fontsize=10,weight="bold",color=TEAL)
        a.set_xlabel("CEM iteration");a.set_ylabel("Best training score (pp)")
        a.grid(axis="y",color=GRID,lw=.5)
    for ax,rows,meth,ref,title in [
        (axes[1,0],contrasts,"cem_minimum","minimum","c  CEM vs minimum PPO"),
        (axes[1,1],mpc,"h4_minimum","h1_minimum","d  Four-quarter vs one-quarter LP")]:
        for metric,sign,color,marker,offset,lab in [
            ("coverage_pp",1,TEAL,"o",-.19,"Coverage"),("gap_pp",-1,BLUE,"s",0,"Gap reduction"),
            ("minimum_pp",1,RUST,"^",.19,"Minimum access")]:
            rs=[next(r for r in rows if r["scenario"]==n and r["method"]==meth and r["reference"]==ref and r["metric"]==metric) for n in names]
            v=sign*np.array([float(r["mean"]) for r in rs])
            ci=sign*np.array([[float(r["boot_lo"]),float(r["boot_hi"])] for r in rs])
            ax.errorbar(v,np.arange(4)+offset,xerr=[v-ci.min(1),ci.max(1)-v],color=color,fmt=marker,capsize=2,ms=4,lw=1,label=lab)
        ax.axvline(0,color="#80909B",lw=.8);ax.set_yticks(range(4),labels);ax.invert_yaxis()
        ax.set_title(title,loc="left",fontsize=10,weight="bold",color=TEAL)
        ax.set_xlabel("Benefit (pp)");ax.grid(axis="x",color=GRID,lw=.5)
    handles, names=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,names,frameon=False,fontsize=8,loc="lower center",bbox_to_anchor=(.5,.04),ncol=3)
    fig.text(.055,.953,"Learned and model-based alternatives to PPO",fontsize=16,weight="bold")
    fig.text(.055,.903,"Five GPU search seeds per objective; fresh independent evaluation banks.",fontsize=9)
    fig.text(.055,.012,"c: crossed seed and path bootstrap. d: paired path bootstrap. Positive is favourable in both panels.",fontsize=7)
    save(fig,dest,"gpu_search")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for ext in ("pdf","png","svg"):
                f=Path(d)/("gpu_search."+ext)
                if not f.stat().st_size:raise ValueError("Empty figure")
                print("GPU search figure",ext,"exact" if f.read_bytes()==(DEST/f.name).read_bytes() else "renderer differs")
    else:draw(DEST)

