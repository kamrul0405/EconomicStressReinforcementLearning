"""Compact evidence for the trained-controller comparison; no interpolated checkpoints."""
import numpy as np,pandas as pd
from scarcity_env import O
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#142E4C';blue='#185D9D';red='#AD4429';grey='#435670'
m=pd.read_csv(O/'budgets.csv').query("rule=='informed' and test=='MRI' and schedule!='pilot'")
i=pd.read_csv(O/'insurance.csv').query("benchmark=='ordinary' and price==2")
z=pd.read_csv(O/'joint.csv')
order=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','COLONOSCOPY','GASTROSCOPY']
labels=['MRI','CT','Ultrasound','Cardiac echo','Colonoscopy','Gastroscopy']
fig,(a,b,c)=plt.subplots(1,3,figsize=(10.6,3.0),gridspec_kw={'width_ratios':[1.17,1,1]})
fig.subplots_adjust(top=.75,bottom=.18,left=.043,right=.978,wspace=.46)
for ax,title,sub in zip([a,b,c],['A   Training stability','B   Cost advantage','C   Emergency cover'],['MRI saving vs buying (%)','vs fitted threshold rule (%)','Reduction vs ordinary PPO (%)']):
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=4,labelsize=10,colors=grey)
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color=ink,pad=22)
    ax.text(0,1.06,sub,transform=ax.transAxes,fontsize=10,color=grey)
for name,col,label in [('constant',red,'Fixed'),('anneal',blue,'Tapered')]:
    d=m[m.schedule==name]
    x=d['update'].to_numpy()
    a.plot(x,d.saving,'o-',lw=1.7,ms=4.6,color=col,label=label)
    a.fill_between(x,d.worst.to_numpy(),d.best.to_numpy(),color=col,alpha=.12)
a.legend(loc='upper left',fontsize=9.5,frameon=False,ncol=2,columnspacing=1,handlelength=1.4,borderaxespad=0.15)
a.set(xticks=[100,900,1800,3600],ylim=(-.15,9.5),yticks=[0,2,4,6,8],xlabel='PPO updates')
a.axhline(0,c=grey,lw=.6)
b.axvline(0,c=grey,lw=.8)
for j,k in enumerate(order):
    s=z[(z.comparator=='threshold')&(z.test==k)].iloc[0]
    y=5-j
    col=blue if s.lo>0 else grey
    b.plot([s.lo,s.hi],[y,y],color=col,lw=1.7)
    b.scatter(s.saving_pct,y,c=col,s=27,zorder=3)
    f=i[i.test==k].emergency_reduction_pct.iloc[0]
    c.barh(y,f,color=blue if k!='CT' else red,height=.54)
    c.text(f+.8,y,f'{f:.1f}',va='center',color=ink,fontsize=10,fontweight='bold')
b.set(yticks=range(6),yticklabels=labels[::-1],xlim=(-1.7,2.85),ylim=(-.5,5.5),xticks=[-1,0,1,2])
b.tick_params(axis='y',labelsize=9.7)
c.set(yticks=[],xlim=(0,36),ylim=(-.5,5.5),xticks=[0,10,20,30])
fig.savefig(O/'transfer_ppo.pdf',metadata={'CreationDate':None})
