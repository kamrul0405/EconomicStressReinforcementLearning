"""Compact evidence for the trained-controller comparison; no interpolated checkpoints."""
import numpy as np,pandas as pd
from scarcity_env import O
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#142E4C';blue='#185D9D';red='#AD4429';grey='#435670'
m=pd.read_csv(O/'budgets.csv').query("rule=='informed' and test=='MRI' and schedule!='pilot'")
i=pd.read_csv(O/'insurance.csv').query("benchmark=='ordinary' and price==2")
z=pd.read_csv(O/'activation_taper/comparison.csv').query("lag==1 and credit==0")
q=pd.read_csv(O/'activation/schedules.csv').query("scenario=='base' and limit<=113")
order=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','COLONOSCOPY','GASTROSCOPY','DEXA_SCAN','FLEXI_SIGMOIDOSCOPY']
labels=['MRI','CT','Ultrasound','Cardiac echo','Colonoscopy','Gastroscopy','DXA','Sigmoidoscopy']
fig,(a,b,c)=plt.subplots(1,3,figsize=(10.75,3.2),gridspec_kw={'width_ratios':[1.04,1,1.14]})
fig.subplots_adjust(top=.75,bottom=.18,left=.043,right=.978,wspace=.47)
for ax,title,sub in zip([a,b,c],['A   Training stability','B   One-month delay','C   Staged expansion'],['MRI saving vs buying (%)','Saving vs instant policy (%)','Best feasible NPV ($m)']):
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=4,labelsize=10,colors=grey)
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color=ink,pad=22)
    ax.text(0,1.06,sub,transform=ax.transAxes,fontsize=10,color=grey)
for name,col,label in [('constant',red,'Fixed'),('anneal',blue,'Tapered')]:
    d=m[m.schedule==name]
    x=d['update'].to_numpy()
    a.plot(x,d.saving,'o-',lw=1.7,ms=4.6,color=col,label=label)
    a.fill_between(x,d.worst.to_numpy(),d.best.to_numpy(),color=col,alpha=.12)
a.legend(loc='upper left',fontsize=9.5,frameon=False,ncol=2,columnspacing=1,handlelength=1.4)
a.set(xticks=[100,900,1800,3600],ylim=(-.15,9.8),yticks=[0,2,4,6,8],xlabel='PPO updates')
a.axhline(0,c=grey,lw=.6)
b.axvline(0,c=grey,lw=.8)
for j,k in enumerate(order):
    s=z[(z.comparison=='instant')&(z.test==k)].iloc[0]
    y=7-j
    col=blue if s.lo>0 else grey
    b.plot([s.lo,s.hi],[y,y],color=col,lw=1.7)
    b.scatter(s.saving_pct,y,c=col,s=22,zorder=3)
b.set(yticks=range(8),yticklabels=labels[::-1],xlim=(-1.6,3.77),ylim=(-.5,7.5),xticks=[-1,0,1,2,3])
b.tick_params(axis='y',labelsize=9.4)
for v,label,col in [(1,'Equal life',blue),(0,'Fixed exit',red)]:
    g=q[q.aligned==v]
    c.plot(g.limit,g.expected_npv,'o-',lw=1.8,ms=4.0,color=col,label=label)
c.set(xticks=[106,108,110,113],yticks=[4,8,12,16],ylim=(2,19),xlabel='Funding limit ($m)')
c.legend(loc='upper left',ncol=2,frameon=False,fontsize=9.2,handlelength=1.3,handletextpad=.4,columnspacing=1,borderaxespad=.05)
fig.savefig(O/'activation/lead.pdf',metadata={'CreationDate':None})
