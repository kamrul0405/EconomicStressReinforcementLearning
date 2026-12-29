"""Print-quality learning curves and paired held-out contrasts."""
import argparse
import csv
from pathlib import Path
import tempfile
import numpy as np
from extension_figure import plt,save,TEAL,BLUE,RUST,GRID,ROOT

DEST=ROOT/"figures/gpu_ppo"
def read(name):
    with (ROOT/"results/gpu_ppo"/name).open() as f:return list(csv.DictReader(f))

def draw(dest):
    rows=read("training.csv");cs=read("contrasts.csv")
    names=["nominal","price_disparity","capital_cut","demand_shift"]
    labs=["Nominal","Price disparity","Capital cut","Demand shift"]
    fig,ax=plt.subplots(2,2,figsize=(8.1,6.4))
    fig.subplots_adjust(left=.15,right=.98,top=.86,bottom=.18,hspace=.59,wspace=.7)
    for a,w,title,color in [(ax[0,0],0.,"a  Coverage objective",BLUE),
                            (ax[0,1],.25,"b  Minimum-access objective",TEAL)]:
        curves=[]
        for seed in (11,12,13,14,15):
            rs=[r for r in rows if float(r["weight"])==w and int(float(r["seed"]))==seed]
            x=np.array([float(r["transitions"])/1e6 for r in rs])
            y=np.array([float(r["coverage_pp"])+w*float(r["minimum_pp"]) for r in rs])
            curves.append(y);a.plot(x,y,color=color,alpha=.24,lw=.8)
        a.plot(x,np.mean(curves,axis=0),color=color,lw=1.8)
        a.set_title(title,loc="left",fontsize=10,weight="bold",color=TEAL)
        a.set_xlabel("Training transitions (millions)")
        a.set_ylabel("Validation score (pp)");a.grid(axis="y",color=GRID,lw=.5)
    for a,meth,ref,title in [
        (ax[1,0],"shared_ppo_minimum","cem_minimum","c  PPO vs matched-policy CEM"),
        (ax[1,1],"shared_ppo_minimum","shared_ppo_coverage","d  Minimum vs coverage PPO")]:
        for metric,sign,color,marker,offset,lab in [
            ("coverage_pp",1,TEAL,"o",-.19,"Coverage"),("gap_pp",-1,BLUE,"s",0,"Gap reduction"),
            ("minimum_pp",1,RUST,"^",.19,"Minimum access")]:
            rs=[next(r for r in cs if r["scenario"]==n and r["method"]==meth and r["reference"]==ref and r["metric"]==metric) for n in names]
            y=sign*np.array([float(r["mean"]) for r in rs])
            ci=sign*np.array([[float(r["boot_lo"]),float(r["boot_hi"])] for r in rs])
            a.errorbar(y,np.arange(4)+offset,xerr=[y-ci.min(1),ci.max(1)-y],color=color,fmt=marker,capsize=2,ms=4,lw=1,label=lab)
        a.axvline(0,color="#80909B",lw=.8);a.set_yticks(range(4),labs);a.invert_yaxis()
        a.set_title(title,loc="left",fontsize=10,weight="bold",color=TEAL)
        a.set_xlabel("Benefit (pp)");a.grid(axis="x",color=GRID,lw=.5)
    handles,labels=ax[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=8,loc="lower center",bbox_to_anchor=(.5,.045),ncol=3)
    fig.text(.055,.956,"Extended clipped PPO: learning and generalisation",fontsize=15,weight="bold")
    fig.text(.055,.907,"Ten independent fits, 2.048 million transitions each, with GPU-simulated rollouts.",fontsize=9)
    fig.text(.055,.014,"a,b: fixed validation bank, lines by seed and mean. c,d: crossed seed/path bootstrap 95% intervals.",fontsize=7)
    save(fig,dest,"gpu_ppo")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as d:
            draw(Path(d))
            for ext in ("pdf","png","svg"):
                f=Path(d)/("gpu_ppo."+ext)
                if not f.stat().st_size:raise ValueError("Empty figure")
                print("GPU PPO figure",ext,"exact" if f.read_bytes()==(DEST/f.name).read_bytes() else "renderer differs")
    else:draw(DEST)

