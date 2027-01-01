"""Make the recorded-volume transfer figure from audited results."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
out=Path('results/diagnostics')
s=pd.read_csv(out/'summary.csv')
c=pd.read_csv(out/'controls.csv')
e=pd.read_csv(out/'episodes.csv')
p=pd.read_csv(out/'spot.csv')
ink='#162D49';blue='#235D9B';red='#AB4428';grey='#53657A'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey})
f,(a,b)=plt.subplots(1,2,figsize=(9,2.82))
f.subplots_adjust(left=.061,right=.978,top=.775,bottom=.215,wspace=.24)
for ax in [a,b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4)
    ax.axhline(0,lw=1,color=ink)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
a.set_title('A   How quickly does the advantage fade?',fontweight='bold',fontsize=11,loc='left',pad=17)
b.set_title('B   What if spare capacity costs more?',fontweight='bold',fontsize=11,loc='left',pad=17)
for ax in [a,b]:
    ax.text(0,1.057,'Modelled saving vs buying immediately',fontsize=9.5,color=grey,transform=ax.transAxes)
for i,(name,col) in enumerate([('MRI',blue),('CT',red)]):
    h=c[c.test==name].set_index('rule').loc[['use','stale1','stale2']].pct_vs_buy.to_numpy()
    xx=np.arange(3)+(i-.5)*.34
    a.bar(xx,h,width=.30,color=col,label=name)
    for j,v in zip(xx,h):
        a.text(j,v+(.21 if v>=0 else -.24),f'{v:.1f}',ha='center',va='bottom' if v>=0 else 'top',color=col,weight='bold',fontsize=9)
    g=e[e.test==name];x=np.linspace(0,.6,201)
    y=100*(1-(g.use.sum()+x*g.spot_use.sum())/(g.buy.sum()+x*g.overflow.sum()))
    b.plot(100*x,y,c=col,lw=2.2)
    r=100*p[p.test==name].breakeven.iloc[0]
    b.scatter(r,0,color=col,edgecolor='white',zorder=3,s=44)
    b.text(r+1.6,(.55 if i else 2.0),f'{name} {r:.1f}%',fontsize=9.5,color=col,weight='bold',ha='left' if i else 'right')
a.legend(frameon=False,ncol=2,loc='upper right',columnspacing=1,handlelength=1,handletextpad=.4,borderpad=0)
a.set(xticks=[0,1,2],xticklabels=['Current','1 month','2 months'],ylim=(-5.7,6.8),yticks=[-4,-2,0,2,4,6],xlabel='Additional delay in activity data')
b.set(xlim=(0,60),ylim=(-8.6,6.5),yticks=[-8,-4,0,4],xlabel='Unexpected increase in spot price')
b.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
f.savefig(out/'diagnostics.pdf',metadata={'CreationDate':None})
