"""Investment committee figures/scorecard derived from frozen evidence."""
import argparse,csv,tempfile
from pathlib import Path
import numpy as np
from extension_figure import plt,save,TEAL,BLUE,RUST,GRID,ROOT
import sys
sys.path.insert(0,str(ROOT))
from src import finance as f,australia as au
from src.stress import write_csv
DEST=ROOT/"figures/commercial"
MARKETS=[("US nominal",f.OUT,0,20),("US 6q replay",f.OUT,3,6),("Australia base",au.OUT,0,20),("Australia stress",au.OUT,2,20)]
METHODS=["standard_ppo","priority","financial_ppo","financial_lp"]
LABELS=["Standard PPO","Priority","Finance PPO","Finance LP"]
COLORS=["#718090",BLUE,TEAL,RUST]

def rows():
    rows=[]
    for case,source,i,h in MARKETS:
        with np.load(source/"outcomes.npz",allow_pickle=False) as z:v=z["outcomes"][i]
        for j,method in enumerate(f.METHODS):
            x=v[j,:,:,f.METRICS.index("npv")].ravel()
            capital=v[j,:,:,f.METRICS.index("pv_capex")].ravel()
            # Future residual value required for break-even, based on mean NPV.
            req=max(0.,-x.mean())/f.GAMMA**h
            rows.append([case,method,h,x.mean(),capital.mean(),100*(x/capital).mean(),np.quantile(x,.1),100*np.mean(x<0),req])
    return rows

def draw(dest,score):
    dest.mkdir(parents=True,exist_ok=True)
    write_csv(dest/"capital_scorecard.csv",["case","method","quarters","mean_npv","mean_pv_capex","npv_over_pv_capex_pct","p10_npv","negative_npv_pct","required_terminal_residual_at_mean"],score)
    q=au.profile()[2]
    fig,axs=plt.subplots(1,2,figsize=(8.4,3.65))
    fig.subplots_adjust(left=.11,right=.98,top=.74,bottom=.23,wspace=.54)
    ax=axs[0]
    for i,(name,c) in enumerate(zip(["MRI","CT","Ultrasound","Radiography","Nuclear"],[TEAL,RUST,BLUE,"#789B5C","#8062A0"])):
        ax.plot(np.arange(11),q[:,i],marker="o",ms=2,lw=1.4,color=c,label=name)
    ax.axvline(5,color="#87949D",ls="--",lw=.8)
    ax.set_xticks([0,5,10],["FY15","FY20","FY25"])
    ax.set_ylabel("Medicare services (million)")
    ax.set_title("a  Australian activity observations",loc="left",fontsize=10,color=TEAL,weight="bold")
    ax.legend(frameon=False,fontsize=6.5,ncol=2,loc="center",bbox_to_anchor=(.43,.53))
    ax=axs[1]
    x=np.arange(len(MARKETS));width=.19
    for k,(method,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
        vals=[next(r[5] for r in score if r[0]==case and r[1]==method) for case,*_ in MARKETS]
        ax.bar(x+(k-1.5)*width,vals,width,color=color,label=label)
    ax.set_xticks(x,["US\nnominal","US\n6q replay","AU\nbase","AU\nstress"],fontsize=8)
    ax.set_ylabel("NPV / PV capital (%)")
    ax.axhline(0,color="#6C7980",lw=.7)
    ax.set_title("b  Discounted return per capital unit",loc="left",fontsize=10,color=TEAL,weight="bold")
    ax.legend(frameon=False,fontsize=7,ncol=2,loc="upper right")
    for ax in axs:ax.grid(axis="y",color=GRID,lw=.4);ax.set_axisbelow(True)
    fig.text(.045,.945,"The investment hurdle: growth does not ensure value",fontsize=15,weight="bold")
    fig.text(.045,.855,"Frozen policy transfer and cash-flow stress using the same hypothetical economic assumptions.",fontsize=8.1)
    fig.text(.045,.055,"a: approximate chart-digitised AIHW annual observations (dashed line: initial replay mix).",fontsize=7)
    fig.text(.045,.023,"b: synthetic NPV divided by discounted capex; horizons differ, so ratios are not annualised returns.",fontsize=7)
    save(fig,dest,"commercial")

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");args=p.parse_args()
    score=rows()
    if args.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d);draw(dest,score);check_table(dest/"capital_scorecard.csv",DEST/"capital_scorecard.csv")
            for ext in ("pdf","png","svg"):
                p=dest/f"commercial.{ext}";assert p.stat().st_size
                print("Commercial figure",ext,"exact" if p.read_bytes()==(DEST/p.name).read_bytes() else "renderer differs")
    else:draw(DEST,score)
if __name__=="__main__":main()
