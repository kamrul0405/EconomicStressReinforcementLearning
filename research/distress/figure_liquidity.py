import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
navy='#17344A';teal='#137D84';orange='#D28A3C';red='#B54A52';grey='#8FA3B2'
c=pd.read_csv('results/liquidity/shortfall_curves.csv')
d=pd.read_csv('results/liquidity/reserve_constrained_dp.csv')
fig,ax=plt.subplots(1,2,figsize=(11.4,3.7),layout='constrained')
k=c[c.context==11].groupby(['reserve','policy'])[['shortfall_probability','positive_npv_shortfall_probability']].mean().reset_index()
for name,col,ls in [('PPO full',red,'-'),('Fixed plan',navy,'--'),('No response',grey,':')]:
 g=k[k.policy==name];ax[0].step(g.reserve,100*g.shortfall_probability,where='post',lw=2.2,label=name,color=col,ls=ls)
g=k[k.policy=='PPO full'];ax[0].fill_between(g.reserve,0,100*g.positive_npv_shortfall_probability,step='post',alpha=.17,color=red,label='PPO: shortfall and positive NPV')
ax[0].axvline(.10,color=orange,ls='--',lw=1)
ax[0].scatter(.10,93.333333,s=40,color=red,zorder=4);ax[0].annotate('93.3% shortfall\n76.3% shortfall + positive NPV',(.10,93.333333),(.17,83),arrowprops={'arrowstyle':'-','color':red},fontsize=8.5)
ax[0].set(xlim=(0,.30),ylim=(-2,105),xlabel='Initial cash reserve (model units)',ylabel='Weighted path probability (%)')
ax[0].legend(loc='lower right',fontsize=8,frameon=False);ax[0].grid(axis='y',alpha=.18)
ax[0].set_title('A  |  Funding risk of frozen policies',loc='left',fontweight='bold',fontsize=11)
g=d[(d.context==11)&(d.step==.001)];g2=d[(d.context==11)&(d.step==.002)]
ax[1].axvspan(0,.08,color=grey,alpha=.13,label='No all-path feasible policy on grid')
ax[1].step(g.reserve,g.npv,where='post',color=teal,lw=2.4,label='Reserve-constrained exact DP')
ax[1].step(g2.reserve,g2.npv,where='post',color=orange,ls=':',lw=1.5,label='Coarser cash grid')
ax[1].axhline(.008203,color=navy,ls='--',lw=1.2,label='Unconstrained optimum')
ax[1].scatter([.10,.15],[.002988,.008203],color=teal,zorder=5)
ax[1].annotate('+0.00299',(.10,.002988),(.105,.0014),fontsize=8.5)
ax[1].annotate('+0.00820',(.15,.008203),(.16,.0066),fontsize=8.5)
ax[1].set(xlim=(0,.30),ylim=(-.0005,.0102),xlabel='Initial cash reserve (model units)',ylabel='Incremental NPV (model units)')
ax[1].set_title('B  |  Value with hard funding constraints',loc='left',fontweight='bold',fontsize=11)
ax[1].legend(loc='lower right',fontsize=8,frameon=False);ax[1].grid(axis='y',alpha=.18)
fig.savefig('figures/liquidity_risk.pdf',bbox_inches='tight');fig.savefig('figures/liquidity_risk.png',bbox_inches='tight',dpi=220)
