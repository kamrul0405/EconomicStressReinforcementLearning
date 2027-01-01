"""Compact evidence for the trained-controller comparison; no interpolated checkpoints."""
import numpy as np,pandas as pd
from scarcity_env import O
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#142E4C';blue='#185D9D';red='#AD4429';grey='#435670'
m=pd.read_csv(O/'budgets.csv').query("rule=='informed' and test=='MRI' and schedule!='pilot'")
i=pd.read_csv(O/'insurance.csv').query("benchmark=='ordinary' and price==2")
z=pd.read_csv(O/'contracts/comparisons.csv')
t=pd.read_csv(O/'contracts/local_errors.csv')
order=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','COLONOSCOPY','GASTROSCOPY','DEXA_SCAN','FLEXI_SIGMOIDOSCOPY']
labels=['MRI','CT','Ultrasound','Cardiac echo','Colonoscopy','Gastroscopy','DXA','Sigmoidoscopy']
fig,(a,b,c)=plt.subplots(1,3,figsize=(10.6,3.12),gridspec_kw={'width_ratios':[1.17,1,1]})
fig.subplots_adjust(top=.75,bottom=.18,left=.043,right=.978,wspace=.47)
for ax,title,sub in zip([a,b,c],['A   Training stability','B   Cost advantage','C   Wrong quote'],['MRI saving vs buying (%)','vs repriced threshold (%)','First decision changed (%)']):
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=4,labelsize=10,colors=grey)
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color=ink,pad=22)
    ax.text(0,1.06,sub,transform=ax.transAxes,fontsize=10,color=grey)
for name,col,label in [('constant',red,'Fixed'),('anneal',blue,'Tapered')]:
    d=m[m.schedule==name]
    x=d['update'].to_numpy()
    a.plot(x,d.saving,'o-',lw=1.7,ms=4.6,color=col,label=label)
    a.fill_between(x,d.worst.to_numpy(),d.best.to_numpy(),color=col,alpha=.12)
a.legend(loc='upper left',fontsize=9.5,frameon=False,ncol=2,columnspacing=1,handlelength=1.4)
a.set(xticks=[100,900,1800,3600],ylim=(-.15,8.9),yticks=[0,2,4,6,8],xlabel='PPO updates')
a.axhline(0,c=grey,lw=.6)
b.axvline(0,c=grey,lw=.8)
for j,k in enumerate(order):
    s=z[(z.comparator=='tuned')&(z.test==k)].iloc[0]
    y=7-j
    col=blue if s.lo>0 else grey
    b.plot([s.lo,s.hi],[y,y],color=col,lw=1.7)
    b.scatter(s.saving_pct,y,c=col,s=22,zorder=3)
    for term,col,marker in [('commit',blue,'o'),('rent',red,'s'),('emergency',grey,'^')]:
        h=t[(t.test==k)&(t.term==term)].switched_pct.iloc[0]
        c.scatter(h,y,c=col,marker=marker,s=22)
    c.axhline(y,color='#D8E0EB',lw=.65,zorder=0)
b.set(yticks=range(8),yticklabels=labels[::-1],xlim=(-1.22,2.85),ylim=(-.5,7.5),xticks=[-1,0,1,2])
b.tick_params(axis='y',labelsize=9.4)
c.set(yticks=[],xlim=(0,5.4),ylim=(-.5,7.5),xticks=[0,1,2,3,4,5])
fig.savefig(O/'contracts/transfer_terms.pdf',metadata={'CreationDate':None})
