"""Make the public results figure from released aggregates (no prices)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycle import pd, OUT
import numpy as np
from pathlib import Path

def render():
    navy,orange,blue,grey,grid="#122544","#BC4A22","#2259A3","#52617B","#DCE4EC"
    t=pd.read_csv(OUT/"paired.csv").query("groups=='original' and rule=='chg'").set_index(["period","test"])
    f=plt.figure(figsize=(10.6,6.35),dpi=175,facecolor="white")
    def label(x,y,s,size=11,c=navy,w="normal"):
        f.text(x,y,s,fontsize=size,color=c,weight=w,va="top")
    label(.04,.955,"HEALTHCARE   /   CASH AFTER INVESTMENT                                      US EQUITIES    2014–26",10,grey,"bold")
    label(.04,.88,"Picking companies vs choosing subsectors",22,navy,"bold")
    label(.04,.79,"Same cash-flow signal, eligible companies and dates. Net annualised arithmetic returns.",12,grey)
    ax=f.add_axes([.267,.247,.591,.425])
    for x in [-8,-4,0,4,8]:
        ax.axvline(x,color=grid if x else grey,lw=1 if x else 1.3,zorder=0)
    for i,period in enumerate(["full","low","high"]):
        for j,(key,c) in enumerate([("within",blue),("net",orange)]):
            a=t.loc[(period,key)]
            y=2-i+.14-.28*j
            ax.plot([a.low,a.high],[y,y],lw=2.4,color=c,solid_capstyle="round")
            ax.scatter([a.estimate],[y],s=55,color=c,zorder=3,ec="white",lw=.8)
            ax.text(10.4,y,f"{a.estimate:+.2f}%",color=c,va="center",ha="left",fontsize=11,weight="bold",clip_on=False)
    ax.set(xlim=(-9,10),ylim=(-.5,2.5))
    ax.set_xticks([-8,-4,0,4,8],["−8%","−4%","0%","+4%","+8%"])
    ax.set_yticks([2,1,0],["Full sample  ·  50 qtrs","Below 3%  ·  34 qtrs","At least 3%  ·  16 qtrs"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,labelcolor=grey,labelsize=10)
    label(.266,.717,"●  Within peer groups",11,blue,"bold")
    label(.565,.717,"●  Across peer groups",11,orange,"bold")
    label(.04,.15,"The 16 higher-rate quarters were one continuous stretch, not 16 independent tests.",11,navy,"bold")
    label(.04,.094,"Rate: US 3-month Treasury yield. Lines: descriptive 95% four-quarter block intervals. Each book is 50% long, 50% short.",9,grey)
    label(.04,.055,"Retrospective sample. Costs: 0.45% per quarter. No allowance for failed borrow. Sources: SEC, Federal Reserve, Yahoo Finance.",9,grey)
    f.savefig(OUT/"selection.png",facecolor="white")
    plt.close(f)

if __name__=="__main__":render()
