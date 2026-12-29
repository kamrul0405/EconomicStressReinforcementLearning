import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import t
O=Path('results');F=Path('figures');F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#172D40','xtick.color':'#172D40','ytick.color':'#172D40','axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
teal='#087C78';navy='#18334D';rust='#BD5C3B';muted='#7C9BAE';blue='#516EAA'
def save(fig,n):
 fig.savefig(F/f'{n}.pdf',bbox_inches='tight',pad_inches=.12)
 fig.savefig(F/f'{n}.png',dpi=280,bbox_inches='tight',pad_inches=.12)
 plt.close(fig)
s=pd.read_csv(O/'matched_summary.csv');r=pd.read_csv(O/'sensitivity.csv')
f,ax=plt.subplots(1,2,figsize=(7.15,3.25),layout='constrained')
m=s[(s.cohort=='all')].set_index('metric');r=r[r.subset=='all'].set_index('metric')
labs=['Discharge growth','Revenue growth','Operating margin','Pre-trend margin']
for i,k in enumerate(['vol_DID','revenue_DID','margin_DID','pretrend_margin_DID']):
 row=m.loc[k];ax[0].errorbar(row['mean'],i,xerr=[[row['mean']-row.lo],[row.hi-row['mean']]],fmt='o',capsize=4,color=[teal,blue,rust,muted][i],lw=2)
ax[0].axvline(0,ls='--',color='#9CA9B3',lw=1);ax[0].set_yticks(range(4),labs);ax[0].invert_yaxis();ax[0].set_title('a  Matched real closure events',loc='left');ax[0].set_xlabel('Relative change (log-pp or pp)')
for i,k in enumerate(['trend_adjusted_volume','trend_adjusted_margin']):
 row=r.loc[k];ax[0].errorbar(row['mean'],i if i==0 else 2,xerr=[[row['mean']-row.lo],[row.hi-row['mean']]],fmt='s',mfc='white',capsize=3,color=navy,alpha=.75,lw=1.1)
ax[0].text(.02,-.25,'Open squares: linear pre-trend sensitivity',transform=ax[0].transAxes,fontsize=8,color=navy)
v=pd.read_csv(O/'forecast_comparison.csv');v=v[v.test_year=='all'].set_index('model')
x=np.arange(2);w=.32
for i,(key,col,label) in enumerate([('own',teal,'Own financial data'),('network',muted,'+ geographic distress')]):
 y=[v.loc[f'{a}_{key}','mae_pp'] for a in ['ridge','hgb']]
 ax[1].bar(x+(i-.5)*w,y,w,color=col,label=label)
 for X,Y in zip(x+(i-.5)*w,y):ax[1].text(X,Y+.025,f'{Y:.2f}',ha='center',fontsize=8)
ax[1].set_ylim(7.8,8.8);ax[1].set_xticks(x,['Ridge','Gradient boost']);ax[1].set_ylabel('Held-out margin-change MAE (pp)');ax[1].set_title('b  Network prediction fails',loc='left');ax[1].legend(frameon=False,loc='upper right',fontsize=7)
save(f,'empirical')
d=pd.concat([pd.read_csv(O/'closure_mdp_results.csv'),pd.read_csv(O/'closure_ppo_results.csv')])
v=d.groupby(['context','policy']).npv.mean().unstack()
fig,ax=plt.subplots(1,2,figsize=(7.15,3.45),layout='constrained')
q=pd.read_csv(O/'closure_ppo_training.csv')
for policy,col in [('PPO full',teal),('PPO capacity-masked',muted)]:
 g=q[q.policy==policy].groupby('transitions').npv.agg(['mean','min','max'])
 ax[0].plot(g.index/1e6,g['mean'],label=policy,color=col,lw=2)
 ax[0].fill_between(g.index/1e6,g['min'],g['max'],color=col,alpha=.2)
ax[0].axhline(v['Exact financial DP'].mean(),color=navy,ls='--',label='Exact DP')
ax[0].set_title('a  Matched PPO learning',loc='left');ax[0].set_xlabel('Active transitions per fit (millions)');ax[0].set_ylabel('Exact mean NPV (units)');ax[0].legend(frameon=False,fontsize=8)
gap=(v['PPO full']-v['PPO capacity-masked']).to_numpy().reshape(4,3)
im=ax[1].imshow(gap,cmap='RdBu',vmin=-.033,vmax=.033,aspect='auto')
for i in range(4):
 for j in range(3):ax[1].text(j,i,f'{gap[i,j]:+.3f}',ha='center',va='center',color='white' if abs(gap[i,j])>.018 else navy,fontsize=9)
ax[1].set_yticks(range(4),['Low / low','Low / high','High / low','High / high']);ax[1].set_xticks(range(3),['0','.5','.9']);ax[1].set_xlabel('Demand persistence');ax[1].set_title('b  Value of capacity information',loc='left');fig.colorbar(im,ax=ax[1],shrink=.75,label='NPV difference')
save(fig,'learning')
fig,ax=plt.subplots(1,2,figsize=(7.15,3.35),layout='constrained')
g=d.groupby('policy')[['npv','fulfilment']].mean()
for label,c,mk in [('PPO full',teal,'o'),('PPO capacity-masked',muted,'s'),('Exact financial DP',navy,'*'),('No response',rust,'D'),('Immediate A then B',blue,'^'),('Service-max DP','#A7886D','v')]:
 y=g.loc[label];ax[0].scatter(100*y.fulfilment,y.npv,c=c,marker=mk,s=72,label=label)
ax[0].set_xlabel('Discounted displaced workload served (%)');ax[0].set_ylabel('Incremental NPV (units)');ax[0].set_title('a  Financial versus service objective',loc='left');ax[0].legend(frameon=False,fontsize=7,loc='best')
h=d[(d.context==11)].groupby('policy')[['npv_A','npv_B']].mean();labels=['No response','Immediate A then B','PPO full','Exact financial DP']
x=np.arange(len(labels));w=.34
ax[1].bar(x-w/2,h.loc[labels,'npv_A'],w,color=rust,label='A: 60% initial demand')
ax[1].bar(x+w/2,h.loc[labels,'npv_B'],w,color=teal,label='B: 40% initial demand')
ax[1].axhline(0,color='#8798A8',lw=1);ax[1].set_xticks(x,['No response','Immediate','PPO','Exact DP'],rotation=25,ha='right');ax[1].set_ylabel('Receiver NPV (units)');ax[1].set_title('b  Where the value goes',loc='left');ax[1].legend(frameon=False,fontsize=7)
save(fig,'redistribution')
