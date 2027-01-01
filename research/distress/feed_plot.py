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
q=pd.read_csv('results/network/approval.csv').query('line==436 and aligned==1 and preauth==1 and delay==6 and correlation==0 and review<=12')
order=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','COLONOSCOPY','GASTROSCOPY','DEXA_SCAN','FLEXI_SIGMOIDOSCOPY']
labels=['MRI','CT','Ultrasound','Cardiac echo','Colonoscopy','Gastroscopy','DXA','Sigmoidoscopy']
fig,(a,b,c)=plt.subplots(1,3,figsize=(10.75,3.15),gridspec_kw={'width_ratios':[1.04,1,1.14]})
fig.subplots_adjust(top=.75,bottom=.18,left=.043,right=.978,wspace=.47)
for ax,title,sub in zip([a,b,c],['A   Training stability','B   One-month delay','C   Approval speed'],['MRI saving vs buying (%)','Saving vs instant policy (%)','Pooled minus local NPV ($m)']):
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
base=q.query('divisions==1 and review==6').npv.item()
g=q[q.divisions==4].sort_values('review')
x=g.review.values-6;y=g.npv.values-base
c.axhline(0,c=grey,lw=.8)
c.vlines(x,0,y,color=np.where(y>0,blue,red),lw=2.8)
c.scatter(x,y,s=25,color=np.where(y>0,blue,red))
for xx,yy in zip(x,y):
    if xx in [0,3,6]:
        c.text(xx,yy+(.045 if yy>=0 else -.06),f'{yy:+.2f}',color=blue if yy>0 else red,fontsize=9.3,ha='center',va='bottom' if yy>0 else 'top')
c.set(xticks=x,yticks=[-.4,-.2,0,.2,.4],ylim=(-.54,.66),xlim=(-.65,6.65),xlabel='Extra approval time (months)')
fig.savefig(O/'feed'/'control.pdf',metadata={'CreationDate':None})
