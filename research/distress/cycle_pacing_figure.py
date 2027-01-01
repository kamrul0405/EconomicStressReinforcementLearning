"""Draw the sensitivity that a single all-delay stress would miss."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycle import pd,OUT
p=pd.read_csv(OUT/"pacing.csv").query("rate==0.06")
c=pd.read_csv(OUT/"cross_schedule.csv").query("rate==0.06 and schedule_for==actual_late")
blue,orange,navy,grey="#2259A3","#B94518","#122544","#536380"
f=plt.figure(figsize=(10,6.4),dpi=170)
def txt(x,y,s,n=11,b=False,color=navy):
    f.text(x,y,s,va="top",parse_math=False,fontsize=n,color=color,weight="bold" if b else "normal")
txt(.045,.95,"CAPITAL PLANNING    /    100 IMAGING CENTRES                                     SIMULATION",10,True,grey)
txt(.045,.88,"The biggest funding gap came with two delays",22,True)
txt(.045,.797,"Two of four regions ran late, yet the original plan still committed to 99 sites by month six.",12)
ax=f.add_axes([.114,.337,.824,.31])
ax.set(xlim=(-.29,4.29),ylim=(14,25))
ax.spines[:].set_visible(False)
ax.tick_params(length=0,labelcolor=grey,pad=6)
ax.set_xticks(range(5),["0","1","2","3","4"])
ax.set_yticks([15,18,21,24],["$15m","$18m","$21m","$24m"])
ax.grid(axis="y",color="#E0E6F1")
ax.plot(p.late,p.initial_need,"o-",color=orange,ms=8,lw=2.5)
ax.plot(p.late,p.new_need,"s--",color=blue,ms=5,lw=2)
for r in p.itertuples():
    ax.text(r.late,r.initial_need+.62,f"${r.initial_need:.1f}m",ha="center",color=orange,weight="bold",fontsize=10)
for r in c.itertuples():
    ax.text(r.actual_late,11.35,str(r.signed_by_6),ha="center",color=navy,weight="bold",fontsize=11,clip_on=False)
    ax.text(r.actual_late,9.86,str(p.deferred.iloc[r.actual_late]),ha="center",color=blue,weight="bold",fontsize=11,clip_on=False)
txt(.046,.709,"Extra equity required",11,True)
txt(.37,.709,"●   Original schedule",11,True,orange)
txt(.67,.709,"■   Staged schedule",11,True,blue)
txt(.023,.322,"Late regions",9,False,grey)
txt(.023,.245,"Sites by month 6¹",9,False,navy)
txt(.023,.203,"Sites deferred²",9,False,blue)
txt(.045,.133,"¹ Original commitments.   ² Additional sites shifted from month 6 to month 24. All 100 are still signed.",9,False,grey)
txt(.045,.092,"Assumptions: $174.4m starting equity, $261.6m credit line, 6% effective annual interest on drawn debt.",9,False,grey)
txt(.045,.052,"The reserve covers the tested opening delays. This is a modelled cash requirement, not an observed loss.",9,False,grey)
f.savefig(OUT/"pacing.png")
