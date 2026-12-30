import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from pathlib import Path
P=Path('results/underwriting');F=Path('figures');navy='#17344A';teal='#137D84';red='#B54A52';grey='#8FA3B2';orange='#D28A3C'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42})
s=pd.read_csv(P/'reported_snapshot.csv').set_index('ticker').loc[['HCA','UHS','THC','CYH']]
g=pd.read_csv(P/'reverse_stress_grid.csv')
fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
x=np.arange(4)
vals=s.after_capex_margin.to_numpy();ax[0].bar(x,vals,color=[teal if v>=0 else red for v in vals],width=.66);ax[0].axhline(0,c=grey,lw=.8)
for j,v in enumerate(vals):ax[0].text(j,v+(.45 if v>0 else -.85),f'{v:.1f}%',ha='center',fontweight='bold',color=navy)
thc=100*(s.loc['THC','after_capex_bn']-.54)/s.loc['THC','revenue_ttm_bn'];ax[0].scatter(2,thc,marker='D',c='white',edgecolor=orange,s=65,zorder=4,label='Tenet excluding $540m receipt')
ax[0].set_ylim(-3,18.5);ax[0].set_xticks(x,s.index);ax[0].set_ylabel('OCF minus capex / revenue (%)');ax[0].set_title('A  |  Trailing cash conversion, Q3 2026',loc='left',fontweight='bold');ax[0].legend(frameon=False,fontsize=8,loc='upper left');ax[0].grid(axis='y',alpha=.12)
q=g[(g.ocf_haircut==.3)&(g.capex_uplift==.2)&(g.case=='dedicated_CP_backstop_honoured')].pivot(index='ticker',columns='facility_fraction',values='illustrative_residual_bn').loc[s.index]
for j,(f,col) in enumerate([(0.,navy),(.5,grey),(1.,teal)]):
 xx=x+(j-1)*.23;ax[1].bar(xx,q[f],width=.22,color=col,label=f'{int(f*100)}% additional facility')
 for xi,v in zip(xx,q[f]):ax[1].text(xi,v+(.13 if v>=0 else -.18),f'{v:.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=7)
ax[1].axhline(0,color=grey,lw=.8);ax[1].set_xticks(x,s.index);ax[1].set_ylim(-.75,7.3);ax[1].set_ylabel('Illustrative residual (USD bn)');ax[1].set_title('B  |  30% OCF fall + 20% capex rise',loc='left',fontweight='bold');ax[1].legend(frameon=False,loc='upper left',fontsize=8);ax[1].grid(axis='y',alpha=.12)
fig.savefig(F/'underwriting_cash_headroom.pdf',bbox_inches='tight');fig.savefig(F/'underwriting_cash_headroom.png',dpi=230,bbox_inches='tight');plt.close(fig)
# Separate exact reverse stress heatmap with no incremental credit, dedicated CP backstop honoured.
fig,axs=plt.subplots(1,4,figsize=(11,3.3),layout='constrained',sharex=True,sharey=True)
for ax,t in zip(axs,s.index):
 z=g[(g.ticker==t)&(g.facility_fraction==0)&(g.case=='dedicated_CP_backstop_honoured')].pivot(index='capex_uplift',columns='ocf_haircut',values='illustrative_residual_bn').sort_index()
 # scaled residual allows meaningful cross-company visual; annotations in actual USD bn
 z_pct=100*z/s.loc[t,'revenue_ttm_bn'];im=ax.imshow(z_pct,vmin=-6,vmax=20,cmap='RdBu',aspect='auto',origin='lower')
 for i,v in enumerate(z.index):
  for j,h in enumerate(z.columns):ax.text(j,i,f'{z.loc[v,h]:+.1f}',fontsize=7.4,ha='center',va='center',color='white' if z_pct.loc[v,h]>12 or z_pct.loc[v,h]<-3.5 else navy)
 ax.set_xticks(range(6),[str(int(k*100)) for k in z.columns]);ax.set_yticks(range(4),[str(int(k*100)) for k in z.index]);ax.set_xlabel('OCF haircut (%)');ax.set_title(t,fontweight='bold');ax.spines[['left','bottom']].set_visible(False)
axs[0].set_ylabel('Capex uplift (%)');fig.colorbar(im,ax=axs,shrink=.75,label='Residual / trailing revenue (%)')
fig.savefig(F/'underwriting_reverse_stress.pdf',bbox_inches='tight');fig.savefig(F/'underwriting_reverse_stress.png',dpi=230,bbox_inches='tight');plt.close(fig)
m=pd.read_csv(P/'cash_forecast_summary.csv');b=pd.read_csv(P/'paired_cash_bootstrap.csv').iloc[0];v=m[m.cohort=='all'].set_index('method')
fig,ax=plt.subplots(1,2,figsize=(8.3,3.0),layout='constrained')
labels=['TTM average','Cash baseline','Operations extended','Seasonal','Last quarter'];keys=['ttm_average','cash_baseline','operations_extended','seasonal','last_quarter'];vals=v.loc[keys,'mae']
ax[0].barh(range(5),vals,color=[teal,navy,red,grey,grey]);ax[0].set_yticks(range(5),labels);ax[0].invert_yaxis();ax[0].set_xlim(0,6.4);ax[0].set_xlabel('MAE (percentage points)');ax[0].set_title('A  |  Cash conversion forecast test',loc='left',fontweight='bold')
for i,x in enumerate(vals):ax[0].text(x+.08,i,f'{x:.2f}',va='center',fontsize=8)
ax[1].axvspan(-.3,0,color=teal,alpha=.1);ax[1].axvspan(0,1.05,color=red,alpha=.08);ax[1].axvline(0,color=navy,ls='--');ax[1].errorbar(b.delta_mae,0,xerr=[[b.delta_mae-b.lo],[b.hi-b.delta_mae]],fmt='o',c=navy,capsize=5,markersize=7)
ax[1].text(.5,-.32,'+0.50 pp MAE\n95% interval +0.18 to +0.85',ha='center');ax[1].set(xlim=(-.3,1.05),ylim=(-.75,.75),yticks=[],xlabel='Extended minus baseline MAE (pp)');ax[1].set_title('B  |  Added variables worsen forecast',loc='left',fontweight='bold')
fig.savefig(F/'underwriting_forecast.pdf',bbox_inches='tight');fig.savefig(F/'underwriting_forecast.png',dpi=230,bbox_inches='tight')
