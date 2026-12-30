from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.labelcolor':'#243849','xtick.color':'#243849','ytick.color':'#243849'})
navy='#17344A';teal='#137D84';orange='#D28A3C';red='#B54A52';grey='#8FA3B2'
out=Path('figures')
d=pd.read_csv('results/adaptive_value/context_policies.csv')
p=pd.read_csv('results/adaptive_value/ppo_vs_fixed.csv')
fig,ax=plt.subplots(1,2,figsize=(11.2,3.65),gridspec_kw={'width_ratios':[1.2,1]},layout='constrained')
means=d.groupby(['rho','policy']).npv.mean().unstack()
x=np.arange(3);w=.15
for i,(k,label,col) in enumerate([('no_response','No response',grey),('first_year_wait','Wait one year',orange),('fixed_precommit','Fixed ex-ante plan',navy),('adaptive','Adaptive exact',teal)]):
 ax[0].bar(x+(i-1.5)*w,means[k],w,label=label,color=col)
ax[0].scatter(x,p.groupby('rho').npv.mean(),marker='D',s=45,facecolor='white',edgecolor=red,linewidth=1.6,label='Full PPO',zorder=5)
ax[0].set_xticks(x,['0','0.5','0.9']);ax[0].set_xlabel('Demand persistence');ax[0].set_ylabel('Mean incremental NPV (model units)');ax[0].set_title('A  |  Adaptation matters under persistent demand',loc='left',fontweight='bold',fontsize=11);ax[0].legend(fontsize=8,loc='upper left',frameon=False,ncol=2);ax[0].grid(axis='y',alpha=.18)
h=d[d.context==11].set_index('policy').npv
labels=['No response','First-year wait','Temporary only','Fixed plan','Permanent only','Adaptive']
keys=['no_response','first_year_wait','temporary_only','fixed_precommit','permanent_only','adaptive']
vals=h[keys].to_numpy(); yy=np.arange(len(keys))
ax[1].barh(yy,vals,color=[red if v<0 else teal for v in vals]);ax[1].set_yticks(yy,labels);ax[1].invert_yaxis();ax[1].axvline(0,c=navy,lw=.8);ax[1].set_xlim(-.083,.023)
for y,v in zip(yy,vals):ax[1].text(v+(.001 if v>=0 else -.001),y,f'{v:+.3f}',ha='left' if v>=0 else 'right',va='center',fontsize=8)
ax[1].set_xlabel('Incremental NPV (model units)');ax[1].set_title('B  |  Both recipients constrained, persistence 0.9',loc='left',fontweight='bold',fontsize=11)
fig.savefig(out/'adaptive_value.pdf',bbox_inches='tight');fig.savefig(out/'adaptive_value.png',dpi=200,bbox_inches='tight');plt.close(fig)
s=pd.read_csv('results/filing_forecast/metrics.csv');b=pd.read_csv('results/filing_forecast/paired_bootstrap.csv').iloc[0]
fig,ax=plt.subplots(1,2,figsize=(11.2,3.7),gridspec_kw={'width_ratios':[1.25,1]},layout='constrained')
pivot=s.pivot(index='cohort',columns='method',values='mae').loc[['all','CYH','HCA','THC','UHS']]
x=np.arange(5);w=.32;ax[0].bar(x-w/2,pivot.financial_baseline,w,color=navy,label='Financial baseline');ax[0].bar(x+w/2,pivot.operations_extended,w,color=teal,label='With labour, cash flow & capex')
ax[0].set_xticks(x,['All (58)','CYH (15)','HCA (15)','THC (13)','UHS (15)']);ax[0].set_ylabel('Mean absolute error (percentage points)');ax[0].set_title('A  |  Held-out pre-tax margin forecasts',loc='left',fontweight='bold',fontsize=11);ax[0].legend(frameon=False,fontsize=9);ax[0].grid(axis='y',alpha=.18)
ax[1].axvspan(-.25,0,color=teal,alpha=.1);ax[1].axvspan(0,.8,color=red,alpha=.08);ax[1].axvline(0,color=navy,ls='--');ax[1].errorbar(b.extended_minus_baseline,0,xerr=[[b.extended_minus_baseline-b.lo],[b.hi-b.extended_minus_baseline]],fmt='o',c=navy,capsize=6,markersize=9);ax[1].set_yticks([]);ax[1].set_ylim(-.8,.8);ax[1].set_xlim(-.3,.8);ax[1].text(-.26,.58,'Improves',color=teal,fontweight='bold');ax[1].text(.42,.58,'Worsens',color=red,fontweight='bold');ax[1].text(.24,-.38,'+0.24 pp\n95% interval crosses zero',ha='center',fontsize=10);ax[1].set_xlabel('Extended minus baseline MAE (pp)');ax[1].set_title('B  |  Calendar-quarter block bootstrap',loc='left',fontweight='bold',fontsize=11)
fig.savefig(out/'filing_forecast.pdf',bbox_inches='tight');fig.savefig(out/'filing_forecast.png',dpi=200,bbox_inches='tight');plt.close(fig)
