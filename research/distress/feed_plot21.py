"""Compact evidence for the trained-controller comparison; no interpolated checkpoints."""
import numpy as np,pandas as pd
from scarcity_env import O
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#142E4C';blue='#185D9D';red='#AD4429';grey='#435670'
m=pd.read_csv(O/'budgets.csv').query("rule=='informed' and test=='MRI' and schedule!='pilot'")
q=pd.read_csv('results/network/approval.csv').query('line==436 and aligned==1 and preauth==1 and delay==6 and correlation==0 and review<=12')
fig,(a,b,c)=plt.subplots(1,3,figsize=(10.75,3.15),gridspec_kw={'width_ratios':[1.04,1,1.14]})
fig.subplots_adjust(top=.75,bottom=.18,left=.043,right=.978,wspace=.53)
for ax,title,sub in zip([a,b,c],['A   Training stability','B   Earlier reports','C   Approval speed'],['MRI saving vs buying (%)','Committed capacity change (%)','Pooled minus local NPV ($m)']):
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
z=pd.read_csv(O/'feed'/'timing_mechanism.csv')
b.axvline(0,c=grey,lw=.85)
for j,(service,mode) in enumerate([('MRI','switch'),('MRI','fixed'),('MRI','middle_actor'),('CT','switch'),('CT','fixed'),('CT','middle_actor')]):
    row=z[(z.service==service)&(z['mode']==mode)&(z.component=='buy')].iloc[0]
    y=5-j+(j<3)*.4
    color=red if mode=='switch' else blue
    b.plot([row.low,row.high],[y,y],lw=1.8,color=color)
    b.scatter(row.percent_change,y,c=color,s=25,zorder=3)
    b.text(67,y,f'{row.percent_change:+.1f}',ha='left',va='center',color=color,fontsize=9.2)
b.axhline(2.7,c='#D4DFEA',lw=.7)
b.set(yticks=[5.4,4.4,3.4,2,1,0],yticklabels=['MRI  Age','Fixed 1','Fixed 2','CT  Age','Fixed 1','Fixed 2'],xlim=(-48,98),ylim=(-.62,6.1),xticks=[-40,0,40],xlabel='Months 1-3 vs 3-5')
b.tick_params(axis='y',labelsize=9.3)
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
fig.savefig(O/'feed'/'report_timing.pdf',metadata={'CreationDate':None})
