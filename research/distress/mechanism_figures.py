"""Publication figures for exact controls and event-time analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
R=Path(__file__).resolve().parent/'results'; F=R.parent/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42})
navy='#15334C'; teal='#087C78'; rust='#B34F35'; grey='#7D91A2'; gold='#DCAD60'
def save(fig,name):
    for ext in ['pdf','png']: fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',dpi=260,pad_inches=.10)
    plt.close(fig)
d=pd.read_csv(R/'event_trajectory.csv')
fig,ax=plt.subplots(1,2,figsize=(7.15,2.85),layout='constrained')
for a,metric,title,col,units in zip(ax,['discharges','margin'],['a  Patient volume continues to rise','b  Margin is already changing'],[teal,rust],['Relative discharge growth (log-pp)','Relative operating margin (pp)']):
    g=d[d.metric==metric]; x=g.relative_year
    a.axvspan(-2.25,-.5,color='#E9EDF0'); a.axhline(0,color=grey,ls='--',lw=.8)
    a.errorbar(x,g['mean'],yerr=[g['mean']-g.lo,g.hi-g['mean']],color=col,fmt='o-',capsize=4,lw=2)
    a.set(xticks=x,xticklabels=['-2','-1','0','+1','+2'],xlabel='Fiscal year relative to closure',ylabel=units)
    a.set_title(title,loc='left'); a.text(.04,.93,'Pre-closure',transform=a.transAxes,color=navy,fontsize=8)
save(fig,'event_dynamics')
i=pd.read_csv(R/'information_oracle.csv')
a=pd.read_csv(R/'closure_ppo_results.csv')
nhs=pd.read_csv(R/'nhs_transfer_summary.csv')
fig,axes=plt.subplots(1,2,figsize=(7.15,3.0),layout='constrained')
for ax,market in zip(axes,['US','NHS']):
    g=i[i.market==market].groupby('policy').npv.mean()
    if market=='US':
        v=a.groupby('policy').npv.mean(); learned=[v['PPO capacity-masked'],v['PPO full']]
    else:
        n=pd.read_csv(R/'nhs_retrained'/'closure_ppo_results.csv').groupby('policy').npv.mean()
        learned=[n['PPO capacity-masked'],n['PPO full']]
    exact=[g['masked reactive DP'],g['full-information DP']]
    x=np.arange(2)
    ax.plot(x,exact,'o-',lw=2,color=navy,label='Exact optimum');ax.plot(x,learned,'s--',lw=2,color=teal,label='Learned PPO')
    for j,val in enumerate(exact):ax.annotate(f'{val:.5f}',(j,val),xytext=(12 if j==0 else -4,10),textcoords='offset points',ha='center',fontsize=8,color=navy)
    pad=max(exact+learned)-min(exact+learned)
    ax.set_ylim(min(exact+learned)-.25*pad,max(exact+learned)+.40*pad)
    ax.set(xticks=x,xticklabels=['Capacity hidden','Capacity observed'],ylabel='Incremental NPV (units)')
    ax.set_title(f'{"a" if market=="US" else "b"}  {market} calibration',loc='left')
    ax.legend(frameon=False,fontsize=8,loc='lower right')
save(fig,'information_control')
s=pd.read_csv(R/'routing_surface.csv')
x=np.sort(s.share_A.unique()); y=np.sort(s.emergency_cost.unique())
p=s.pivot(index='emergency_cost',columns='share_A',values='initial_action').to_numpy()
v=s.pivot(index='emergency_cost',columns='share_A',values='B_minus_A').to_numpy()
fig,ax=plt.subplots(1,2,figsize=(7.15,3.2),layout='constrained')
extent=[x.min(),x.max(),y.min(),y.max()]
im=ax[0].pcolormesh(x,y,p,cmap=ListedColormap([rust,teal]),vmin=.5,vmax=2.5,shading='auto')
cb=fig.colorbar(im,ax=ax[0],ticks=[1,2],shrink=.8);cb.ax.set_yticklabels(['Expand A','Expand B'])
lim=max(abs(v.min()),abs(v.max())); im=ax[1].pcolormesh(x,y,v,cmap='RdBu',norm=TwoSlopeNorm(vcenter=0,vmin=-lim,vmax=lim),shading='auto')
ax[1].contour(x,y,v,levels=[0],colors=[navy],linewidths=.8);fig.colorbar(im,ax=ax[1],shrink=.8,label='NPV: B first minus A first')
for a,t in zip(ax,['a  Optimal first decision','b  Value of choosing B over A']):
    a.scatter([.6],[.34],marker='*',s=125,c=gold,edgecolors=navy,zorder=4,label='Base case');a.set(xlabel='Initial workload share allocated to A',ylabel='Emergency cost per unit');a.set_title(t,loc='left');a.legend(loc='lower right',frameon=True,fontsize=8)
save(fig,'routing_surface')
f=pd.read_csv(R/'service_frontier.csv').groupby('service_weight').mean(numeric_only=True)
d=pd.concat([pd.read_csv(R/'closure_mdp_results.csv'),pd.read_csv(R/'closure_ppo_results.csv')]).groupby('policy')[['npv','fulfilment']].mean()
fig,ax=plt.subplots(figsize=(6.9,3.05),layout='constrained')
ax.plot(100*f.fulfilment,f.npv,'o-',ms=3,color=navy,label='Exact weighted-objective policies')
best=f[f.fulfilment>=.95].npv.idxmax();b=f.loc[best]
ax.scatter([100*b.fulfilment],[b.npv],c=gold,edgecolor=navy,s=90,zorder=5)
ax.annotate(f'{100*b.fulfilment:.2f}% served\nNPV {b.npv:.5f}',(100*b.fulfilment,b.npv),xytext=(-99,-27),textcoords='offset points',arrowprops={'arrowstyle':'-','color':navy},fontsize=9)
for name,col,mark in [('No response',rust,'D'),('Immediate A then B',grey,'^'),('PPO full',teal,'s'),('Service-max DP',rust,'v')]:
    z=d.loc[name]; ax.scatter(100*z.fulfilment,z.npv,c=col,marker=mark,s=65,label=name,zorder=4)
ax.axvline(95,color=grey,ls=':',lw=1);ax.set(xlabel='Discounted displaced workload served (%)',ylabel='Incremental NPV (units)');ax.set_title('A service commitment changes the financial optimum',loc='left');ax.legend(frameon=False,fontsize=8,loc='lower left',ncol=2)
save(fig,'service_frontier')
fig,ax=plt.subplots(figsize=(7.15,3.05),layout='constrained');ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
def box(x,y,w,h,title,subtitle,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.10',fc=color,ec='none'))
    ax.text(x+w/2,y+h*.66,title,ha='center',va='center',weight='bold',color='white',fontsize=10)
    ax.text(x+w/2,y+h*.28,subtitle,ha='center',va='center',color='white',fontsize=8)
box(.15,1.45,2.1,1.1,'Closed provider','0.4914 displaced units',navy)
box(3.15,2.48,2.5,1.03,'Receiver A','0.2948  |  60%',rust)
box(3.15,.46,2.5,1.03,'Receiver B','0.1965  |  40%',teal)
for y in [3,1]: ax.annotate('',xy=(3.1,y),xytext=(2.3,2),arrowprops={'arrowstyle':'-|>','lw':2,'color':grey})
ax.annotate('',xy=(4.1,1.56),xytext=(4.1,2.39),arrowprops={'arrowstyle':'<->','color':grey}); ax.text(4.26,1.98,'Redirect if\nspare capacity',va='center',fontsize=7,color=navy)
for y,l,svc,cash,col in [(2.48,'Expand A',.43957,.006314,rust),(.46,'Expand B',.35633,.017967,teal)]:
    ax.text(6.0,y+.85,l,weight='bold',color=col,fontsize=10)
    ax.barh(y+.48,3.5*svc/.491368,left=6,height=.22,color=col);ax.barh(y+.48,3.5*(.491368-svc)/.491368,left=6+3.5*svc/.491368,height=.22,color='#E0E5EA')
    ax.text(6,y+.12,f'{svc:.3f} served   |   +{cash:.5f} contribution',color=navy,fontsize=8)
ax.text(.15,3.75,'Same shock. Same investment cost. Different financial outcomes.',color=navy,weight='bold',fontsize=12)
ax.text(6,.09,'Coloured = served; grey = unserved',fontsize=8,color=navy)
save(fig,'network_mechanism')


