"""Publication figures from saved MC risk results. No interpolated or invented returns."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
O=Path('results/monte_carlo');F=Path('figures')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.labelcolor':'#17344A','xtick.color':'#17344A','ytick.color':'#17344A','pdf.fonttype':42})
navy='#17344A';teal='#137D84';red='#B54A52';grey='#9BAEB9';orange='#C97F35'
q=pd.read_csv(O/'path_quantiles.csv');p=pd.read_csv(O/'plot_paths.csv');risk=pd.read_csv(O/'risk_summary.csv').set_index('policy')
fig,axs=plt.subplots(1,2,figsize=(8.0,3.0),sharey=True,layout='constrained')
for i,(name,ax,col) in enumerate(zip(['Nominal PPO full','Uncertainty PPO full'],axs,[navy,teal])):
 g=q[q.policy==name];spec=p[p.policy==name]
 ax.axhline(0,c='#8798A8',lw=.8)
 ax.fill_between(g.year,g.p05,g.p95,color=col,alpha=.10)
 ax.fill_between(g.year,g.p25,g.p75,color=col,alpha=.18)
 for _,z in spec.groupby('draw'):
  ax.plot(z.year,z.npv,color=teal if z.npv.iloc[-1]>0 else red,alpha=.15,lw=.42)
 ax.plot(g.year,g['mean'],color=col,lw=2.7,zorder=6)
 ax.plot(g.year,g['median'],color=col,lw=1.35,ls='--',zorder=6)
 ax.set_title(('A  |  Nominal training' if i==0 else 'B  |  Economic-uncertainty training'),loc='left',fontsize=10,fontweight='bold')
 ax.set_xticks(range(7));ax.set_xlabel('Investment horizon (years)')
 ax.text(.03,.95,f"Mean terminal NPV {risk.loc[name,'mean_npv']:+.3f}\nWorst 5% mean {risk.loc[name,'lower5_mean_npv']:+.3f}",transform=ax.transAxes,va='top',fontsize=8.4,color=col,bbox=dict(boxstyle='round,pad=.26',facecolor='white',edgecolor='none',alpha=.87))
 ax.grid(axis='y',alpha=.15)
axs[0].set_ylabel('Cumulative discounted value\n(model units)')

fig.savefig(F/'monte_carlo_paths.pdf',bbox_inches='tight');fig.savefig(F/'monte_carlo_paths.png',dpi=240,bbox_inches='tight');plt.close(fig)
z=np.load(O/'paths_raw.npz')
fig,ax=plt.subplots(1,2,figsize=(10.7,3.5),layout='constrained')
for name,key,col in [('Nominal PPO full','nominal_ppo_full',navy),('Uncertainty PPO full','uncertainty_ppo_full',teal)]:
 v=z[key+'_terminal_npv']
 # exact empirical CDF rather than a smoothed density
 x=np.sort(v);ax[0].plot(x,np.arange(1,len(x)+1)/len(x),color=col,label=name,lw=2)
 ax[0].scatter(risk.loc[name,'p05_npv'],.05,c=col,s=28,zorder=4)
ax[0].axvline(0,color=grey,ls='--',lw=1);ax[0].axhline(.05,color=grey,ls=':',lw=1);ax[0].set_xlabel('Terminal incremental NPV (model units)');ax[0].set_ylabel('Cumulative path probability');ax[0].set_title('A  |  Distribution of realised model paths',loc='left',fontweight='bold',fontsize=11);ax[0].legend(frameon=False,fontsize=8)
categories=['Loss\nprobability','Funding shortfall\nat reserve 0.10','Shortfall and\npositive NPV'];keys=['loss_probability','shortfall_probability','positive_npv_shortfall_probability'];x=np.arange(3)
for i,(name,col) in enumerate([('Nominal PPO full',navy),('Uncertainty PPO full',teal)]):
 values=100*risk.loc[name,keys].to_numpy(float);xx=x+(i-.5)*.32;ax[1].bar(xx,values,width=.32,color=col,label=name)
 for xi,v in zip(xx,values):ax[1].text(xi,v+.7,f'{v:.1f}%',ha='center',fontsize=8)
ax[1].set_xticks(x,categories);ax[1].set_ylim(0,41);ax[1].set_ylabel('Simulated path frequency (%)');ax[1].set_title('B  |  Return and financeability are distinct',loc='left',fontweight='bold',fontsize=11);ax[1].grid(axis='y',alpha=.15)
fig.savefig(F/'monte_carlo_risk.pdf',bbox_inches='tight');fig.savefig(F/'monte_carlo_risk.png',dpi=240,bbox_inches='tight')
