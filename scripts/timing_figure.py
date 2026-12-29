"""Scientific mechanism and commercial implication figures."""
import argparse,csv,tempfile,sys
from pathlib import Path
import numpy as np
from extension_figure import plt,save,TEAL,BLUE,RUST,GRID,ROOT
sys.path.insert(0,str(ROOT))
DEST=ROOT/"figures/timing"
def read(path):
    with (ROOT/path).open(encoding="utf8") as fp:return list(csv.DictReader(fp))
def means(source,policy):
    rows=read(source);return np.array([np.mean([float(r["exact_npv"]) for r in rows if r["policy"]==policy and float(r["rho"])==rho]) for rho in (0,.5,.9)])
def draw(dest):
    fig,axs=plt.subplots(2,2,figsize=(7.6,4.75))
    fig.subplots_adjust(left=.11,right=.98,top=.83,bottom=.13,wspace=.46,hspace=.67)
    a=axs[0,0];x=np.arange(3)
    src="results/timing/exact_and_path_summary.csv"
    for label,path,method,col,mark in [
        ("Optimal DP",src,"DP adaptive","#162E40","D"),
        ("Standalone NPV",src,"standalone NPV","#81929D","s"),
        ("PPO original",src,"PPO full",RUST,"o"),
        ("PPO exploring","results/timing_explore/exact_and_path_summary.csv","PPO full",BLUE,"^"),
        ("Double Q exploring","results/timing_doubleq/exploring/exact_and_path_summary.csv","Double Q full",TEAL,"o")]:
        a.plot(x,means(path,method),color=col,marker=mark,ms=3.2,lw=1.1,label=label)
    a.set_xticks(x,["0","0.5","0.9"]);a.set_xlabel("Regime persistence");a.set_ylabel("Exact expected NPV (units)")
    a.set_title("a  Learned policy vs model-based optimum",loc="left",fontsize=9,color=TEAL,weight="bold")
    a.legend(frameon=False,fontsize=6,ncol=2,loc="upper left")
    a=axs[0,1];rec=read("results/timing_shaping/switch_recovery.csv");d=read("results/timing_doubleq/switch_recovery.csv")
    names=["PPO\ninitial","PPO\nexplore","PPO\nshaped","Double Q\ninitial","Double Q\nexplore"]
    v=[100*float(next(r["full_pair_accuracy"] for r in rec if r["training"]==m and r["switch_type"]=="wait-v-invest")) for m in ("unshaped","exploring starts","shaped")]+[100*float(next(r["full_pair_accuracy"] for r in d if r["reset"]==m and r["switch_type"]=="wait-v-invest")) for m in ("initial","exploring")]
    a.bar(np.arange(5),v,color=[RUST,BLUE,"#899BA0","#7294AD",TEAL]);a.set_xticks(np.arange(5),names,fontsize=6.7)
    for j,y in enumerate(v):a.text(j,y+2,f"{y:.0f}%",ha="center",fontsize=7)
    a.set_ylim(0,100);a.set_ylabel("Correct both contexts (%)")
    a.set_title("b  Recovery of 78 wait/invest switches",loc="left",fontsize=9,color=TEAL,weight="bold")
    a=axs[1,0];r=read("results/timing_capital/persistence_threshold.csv")
    x=np.array([float(z["rho"]) for z in r]);y=np.array([float(z["wait_minus_best_invest"]) for z in r]);a.plot(x,y,color=TEAL,lw=1.8);a.axhline(0,color="#718090",lw=.75)
    j=np.where(np.sign(y[:-1])!=np.sign(y[1:]))[0][0];cross=x[j]+(x[j+1]-x[j])*(-y[j])/(y[j+1]-y[j]);a.axvline(cross,color=RUST,ls="--",lw=.9);a.text(cross-.02,max(y)*.58,f"switch ≈ {cross:.2f}",ha="right",fontsize=7,color=RUST)
    a.fill_between(x,y,0,where=y>=0,color=TEAL,alpha=.12);a.fill_between(x,y,0,where=y<0,color=BLUE,alpha=.12)
    a.set_xlabel("Persistence (same current state)");a.set_ylabel("Q(wait) − Q(best purchase)")
    a.set_title("c  Identical state, different optimal timing",loc="left",fontsize=9,color=TEAL,weight="bold")
    a=axs[1,1];r=read("results/timing_capital/option_decomposition.csv");x=np.arange(3)
    v=lambda k:np.array([float(next(z["delta_npv"] for z in r if float(z["rho"])==rho and z["component"]==k)) for rho in (0,.5,.9)])
    tt=v("timing at fixed spend");cc=v("abandonment option")
    a.bar(x,tt,color=BLUE,label="Timing, same 5 units")
    a.bar(x,cc,bottom=tt,color=TEAL,label="Abandonment")
    a.set_xticks(x,["0","0.5","0.9"]);a.set_xlabel("Regime persistence");a.set_ylabel("Option-value premium (NPV)")
    a.set_ylim(0,.78)
    for j,y in enumerate(tt+cc):a.text(j,y+.025,f"{y:.3f}",ha="center",fontsize=7)
    a.set_title("d  Value of deferral vs abandonment",loc="left",fontsize=9,color=TEAL,weight="bold")
    a.legend(frameon=False,fontsize=6.5,loc="upper left")
    for a in axs.flat:a.grid(axis="y",color=GRID,lw=.5);a.set_axisbelow(True)
    fig.text(.04,.955,"When identical economics imply different investment decisions",fontsize=13.5,weight="bold")
    fig.text(.04,.902,"Controlled MDP; three contexts share the same stationary demand and current cash contribution.",fontsize=8)
    fig.text(.04,.025,"Synthetic capital units. Greedy final policies, five paired learning seeds. Masked agents cannot recover both choices.",fontsize=7)
    save(fig,dest,"mechanism")
    # Additional financial/operating implications.
    fig,axs=plt.subplots(2,2,figsize=(7.6,4.75));fig.subplots_adjust(left=.12,right=.98,top=.83,bottom=.13,wspace=.46,hspace=.7)
    a=axs[0,0];m=read("results/timing_capital/regime_mismatch.csv");mat=np.array([[float(next(z["learned_regret"] for z in m if float(z["true_rho"])==x and float(z["assumed_rho"])==y)) for y in (0,.5,.9)] for x in (0,.5,.9)])
    a.imshow(mat,cmap="Blues",vmin=0,vmax=mat.max())
    for i in range(3):
        for j in range(3):a.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=9,color="white" if mat[i,j]>.7 else "#162E40")
    a.set_xticks(range(3),["0","0.5","0.9"]);a.set_yticks(range(3),["0","0.5","0.9"]);a.set_xlabel("Assumed persistence");a.set_ylabel("True persistence")
    a.set_title("a  Misclassified duration: NPV regret",loc="left",fontsize=9,color=TEAL,weight="bold")
    a=axs[0,1];b=read("results/timing_capital/budget_shadow_value.csv")
    for rho,col in [(0,"#899BA0"),(.5,BLUE),(.9,TEAL)]:
        z=[r for r in b if float(r["rho"])==rho and int(r["budget"])>0]
        a.plot([int(r["budget"]) for r in z],[float(r["discrete_marginal_npv"]) for r in z],color=col,lw=1.4,marker="o",ms=2.8,label=f"ρ={rho:g}")
    a.set_xlabel("Total available capital units");a.set_ylabel("Marginal NPV per extra unit");a.legend(frameon=False,fontsize=6.7)
    a.set_title("b  Marginal value of budget headroom",loc="left",fontsize=9,color=TEAL,weight="bold")
    a=axs[1,0];b=read("results/timing_health/service_outcomes.csv")
    for name,col,mar in [("early forced DP",RUST,"s"),("deadline committed DP",BLUE,"D"),("optional DP",TEAL,"o")]:
        z=next(r for r in b if r["policy"]==name and float(r["rho"])==.9)
        a.scatter(float(z["mean_path_fulfilment_pct"]),float(z["mc_npv"]),label=name,color=col,marker=mar,s=28)
    a.set_xlabel("Incremental opportunity filled (%)");a.set_ylabel("Simulated NPV");a.legend(frameon=False,fontsize=6.5)
    a.set_title("c  Financial return vs service activity",loc="left",fontsize=9,color=TEAL,weight="bold")
    a=axs[1,1];r=read("results/timing_health/radnet_yoy.csv");x=np.array([float(z["selected_procedures_yoy_pct"]) for z in r]);y=np.array([float(z["revenue_yoy_pct"]) for z in r])
    a.scatter(x,y,color=TEAL,s=25);m,c=np.polyfit(x,y,1);a.plot([min(x),max(x)],[m*min(x)+c,m*max(x)+c],color=TEAL,lw=.9,ls="--");a.text(.04,.9,"Pearson r = 0.966; n = 7",transform=a.transAxes,fontsize=7)
    a.set_xlabel("Selected procedure count YoY (%)");a.set_ylabel("Group revenue YoY (%)");a.set_title("d  Observed RadNet activity and revenue",loc="left",fontsize=9,color=TEAL,weight="bold")
    for a in axs.flat[1:]:a.grid(axis="y",color=GRID,lw=.5)
    fig.text(.04,.955,"Capital underwriting: information, headroom and service",fontsize=13.5,weight="bold")
    fig.text(.04,.902,"a–c controlled model outputs; d seven disclosed quarters, descriptive not causal.",fontsize=8)
    fig.text(.04,.025,"Service is machine-equivalent incremental activity, not clinical success. Group revenue and systemwide counts differ in scope.",fontsize=7)
    save(fig,dest,"capital_edge")
    # Learning diagnostic; PPO curves are stochastic, Q policy is greedy.
    fig,axs=plt.subplots(1,2,figsize=(7.5,3.1));fig.subplots_adjust(left=.1,right=.98,bottom=.22,top=.8,wspace=.45)
    for a,c in zip(axs,[3,1]):
        for label,path,col in [("Initial", "results/timing/training.csv",RUST),("Exploring", "results/timing_explore/training.csv",TEAL),("Shaped","results/timing_shaping/training.csv",BLUE)]:
            q=[r for r in read(path) if int(float(r["contexts"]))==c]
            steps=sorted(set(int(float(r["update"])) for r in q));ys=np.array([[float(next(r["persistent_value"] for r in q if int(float(r["seed"]))==seed and int(float(r["update"]))==u)) for u in steps] for seed in [11,12,13,14,15]])
            x=np.array(steps)*32768/1e6;a.plot(x,ys.mean(0),color=col,lw=1.25,label=label);a.fill_between(x,ys.min(0),ys.max(0),color=col,alpha=.1)
        a.axhline(2.674883,color="#162E40",ls="--",lw=.8,label="Known-context DP")
        a.set_xlabel("Active transitions (millions)");a.set_ylabel("Exact stochastic-policy NPV")
        a.set_title("a  Persistence observed" if c==3 else "b  Persistence masked",loc="left",fontsize=10,color=TEAL,weight="bold")
        a.grid(axis="y",color=GRID,lw=.5)
    axs[0].legend(frameon=False,fontsize=7,ncol=2)
    fig.text(.04,.95,"Equal compute, different exploration and reward credit",fontsize=13,weight="bold")
    fig.text(.04,.04,"PPO five seeds; persistent regime. Lines are means, bands are ranges. Checkpoints not used to choose deployment.",fontsize=7)
    save(fig,dest,"learning")
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);draw(d)
            for fp in d.glob("*"):assert fp.stat().st_size;print(fp.name,"exact" if fp.read_bytes()==(DEST/fp.name).read_bytes() else "renderer differs")
    else:draw(DEST)
if __name__=="__main__":main()
