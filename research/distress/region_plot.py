"""Reproduce the time-delay and shared-capacity panels in Figure 12."""
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from region_waits import O
ink='#152F4C'; blue='#185796'; red='#B44224'; muted='#51637A'
control=pd.read_csv(O.parent/'diagnostics/controls.csv')
curve=pd.read_csv(O/'curve.csv')
joint=pd.read_csv(O/'joint_claim.csv')
pools=pd.read_csv(O/'pool_cost.csv')
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted})
fig,(a,b,c)=plt.subplots(1,3,figsize=(10,2.84),gridspec_kw={'width_ratios':[1,1.04,1.06]})
fig.subplots_adjust(left=.05,right=.986,top=.747,bottom=.225,wspace=.26)
for ax,lab,desc in zip((a,b,c),['A   Information delay','B   Cost of scarce cover','C   Reserving MRI slots'],['Saving vs immediate purchase','Saving after replacing shortfalls','Uncovered share of excess scans']):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=3)
    ax.set_title(lab,fontweight='bold',fontsize=11.7,loc='left',pad=24)
    ax.text(0,1.065,desc,transform=ax.transAxes,fontsize=9.8,color=muted)
    if ax!=c:
        ax.axhline(0,color=ink,lw=.9)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
for i,(test,col) in enumerate([('MRI',blue),('CT',red)]):
    x=np.arange(3)+(i-.5)*.36
    y=control.query('test==@test').set_index('rule').loc[['use','stale1','stale2']].pct_vs_buy
    a.bar(x,y,width=.325,color=col,label=test)
    for u,v in zip(x,y):
        a.text(u,v+(.32 if v>=0 else -.3),f'{v:.1f}',ha='center',va='bottom' if v>=0 else 'top',color=col,fontsize=9.5,fontweight='bold')
    z=curve.query("test==@test and sizing=='paired'")
    b.plot(z.capacity_pct,z.saving_pct,color=col,lw=2.3,label=test)
    b.scatter(z.capacity_pct[::20],z.saving_pct[::20],s=19,color=col,zorder=3)
    b.text(14.9,z.saving_pct.iloc[-1]+.38,test,ha='right',color=col,fontweight='bold')
a.legend(loc='upper right',ncol=2,handlelength=.9,handletextpad=.35,columnspacing=.65,frameon=False,borderpad=0)
a.set(xticks=[0,1,2],xticklabels=['None','1 month','2 months'],yticks=[-4,0,4],ylim=(-5.8,7.2),xlabel='Extra reporting delay')
b.set(xticks=[5,10,15],yticks=[-3,0,3],ylim=(-4.4,5),xlim=(4.6,15.4),xlabel='Pool as % of baseline')
z=joint.query("test=='MRI' and cap==1 and share==.25").sort_values('release')
e=pools.query("test=='MRI' and cap==1 and rule=='adaptive' and guarantee=='none'").excess.iloc[0]
h=100*z.short.to_numpy()/e
c.barh([2,1,0],h,color=[red,'#8A97AA',blue],height=.59)
for j,v in enumerate(h):
    c.text(v+.07,2-j,f'{v:.2f}%',va='center',color=ink,weight='bold',fontsize=10)
c.set(xticks=[],yticks=[2,1,0],yticklabels=['0%','50%','100%'],xlim=(0,3.91),ylim=(-.48,2.48),xlabel='Unused slots released')
fig.savefig(O/'shared.pdf',metadata={'CreationDate':None})
