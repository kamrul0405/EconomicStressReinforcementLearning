from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
R=Path('results');F=Path('figures')
navy='#172B45';blue='#2A6D9C';slate='#738DA6';rust='#B64A43';gold='#C18A38';light='#DFE7EE'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'text.color':'#191919','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C3CFD9','axes.titleweight':'bold','axes.titlelocation':'left','figure.dpi':150,'savefig.dpi':300})
def save(fig,n):
 fig.savefig(F/(n+'.pdf'),bbox_inches='tight',pad_inches=.12)
 fig.savefig(F/(n+'.png'),bbox_inches='tight',pad_inches=.12)
 plt.close(fig)
# Published HSA aggregate referral sensitivity. Avoid green text.
d=pd.read_csv(R/'routing_empirical/summary.csv');p=pd.read_csv(R/'routing_empirical/pre_route_stress.csv');bt=pd.read_csv(R/'routing_empirical/paired_bootstrap.csv');a=pd.read_csv(R/'routing_empirical/attrition.csv')
fig,ax=plt.subplots(2,2,figsize=(10.2,6.3),layout='constrained')
x=ax[0,0];labels=['Full closures','Linkage accepted','Eligible','Positive reported gain'];counts=[30,18,14,13]
x.barh(np.arange(4),counts,color=[slate,slate,blue,navy]);x.set_yticks(range(4),labels);x.invert_yaxis();x.set_xlim(0,34);x.set_xlabel('Events');x.set_title('A  |  Cohort attrition')
for i,v in enumerate(counts):x.text(v+.5,i,str(v),va='center',weight='bold')
x=ax[0,1];w=.23;xx=np.arange(3)
for i,(meth,c) in enumerate([('referral',navy),('nearest',slate),('gravity',gold)]):
 dd=d[d.method==meth].sort_values('fill');x.bar(xx+(i-1)*w,dd.mean_tv,w,color=c,label=meth.capitalize());x.bar_label(x.containers[-1],fmt='%.2f',fontsize=8,padding=2)
x.set_xticks(xx,['Published only','+5 per cell','+10 per cell']);x.set_ylim(0,1.03);x.set_ylabel('Mean total variation (lower is better)');x.set_title('B  |  Routing forecasts remain imperfect');x.legend(ncol=3,loc='upper center',fontsize=8,frameon=False)
x=ax[1,0];y=np.arange(len(bt))
for i,row in enumerate(bt.itertuples()):
 c=blue if row.comparison.endswith('nearest') else gold
 x.errorbar(row.diff,i,xerr=[[row.diff-row.lo],[row.hi-row.diff]],fmt='o',color=c,capsize=3)
x.axvline(0,color=navy,lw=1,ls='--');x.set_yticks(y,[f'{row.fill:g} | {row.comparison.split()[-1]}' for row in bt.itertuples()]);x.invert_yaxis();x.set_xlabel('Referral minus comparator TV (paired 95% interval)');x.set_title('C  |  Suppression sensitivity')
x=ax[1,1];x.scatter(p.ref_top2_share*100,p.ref_A_share*100,c=navy,s=40,edgecolors='white',linewidth=.6)
x.axhline(60,ls='--',lw=1.2,color=rust,label='Original 60:40 assumption');x.set_xlim(25,105);x.set_ylim(45,100);x.set_xlabel('Top two share of pre-referral prediction (%)');x.set_ylabel('A share within top two (%)');x.set_title('D  |  Pre-referral concentration varies');x.legend(frameon=False,fontsize=8,loc='lower right')
fig.suptitle('Observed referral catchments are not fixed routing probabilities',weight='bold',fontsize=14)
save(fig,'empirical_referral')
# Held-out route and economics uncertainty
d=pd.read_csv(R/'routing_uncertainty/by_route.csv');s=pd.read_csv(R/'routing_uncertainty/summary.csv')
fig,ax=plt.subplots(1,2,figsize=(10.4,3.3),layout='constrained')
for name,label,c,mk in [('Nominal PPO full','Nominal 60:40',slate,'o'),('Economics PPO full','Economic uncertainty',blue,'s'),('Joint PPO full','Routing + economics',navy,'D'),('Scenario oracle','Scenario oracle',gold,'^')]:
 q=d[d.policy==name].sort_values('share_A');ax[0].plot(q.share_A*100,q.npv,label=label,c=c,marker=mk,ms=4)
 ax[1].plot(q.share_A*100,q.fulfilment*100,label=label,c=c,marker=mk,ms=4)
for x,ttl,yl in zip(ax,['A  |  Financial value','B  |  Service trade-off'],['Mean simulated NPV','Discounted service (%)']):
 x.set_title(ttl);x.set_xlabel('Initial share routed to A (%)');x.set_ylabel(yl);x.grid(axis='y',alpha=.22);x.axvline(60,color=slate,ls=':',lw=.9)
ax[0].legend(frameon=False,fontsize=8)
save(fig,'routing_uncertainty')
# Transaction-linked normalized underwriting
g=pd.read_csv(R/'imed_case/project_grid.csv');g=g[(g.fixed_cost==.20)&(g.maintenance==.03)&(g.discount==.11)&(g.debt_fraction==.35)]
r=pd.read_csv(R/'imed_case/rollout_paths.csv');be=pd.read_csv(R/'imed_case/break_even_economics.csv')
fig,ax=plt.subplots(2,2,figsize=(10.4,6.6),layout='constrained')
for label,c,ms in [('PET target',rust,'o'),('PET historical',blue,'s'),('Greenfield target',slate,'^'),('Greenfield historical',navy,'D')]:
 q=g[g.metric_basis==label];ax[0,0].plot(q.ramp_months,q.npv,marker=ms,ms=3,c=c,label=label)
 ax[0,1].plot(q.ramp_months,q.reserve_above_initial_equity,marker=ms,ms=3,c=c)
ax[0,0].axhline(0,color=navy,lw=.9,ls='--');ax[0,0].set_title('A  |  Net present value');ax[0,0].set_ylabel('Equity NPV / initial project capex');ax[0,0].set_xlabel('Months to mature utilisation');ax[0,0].legend(frameon=False,fontsize=8)
ax[0,1].axhline(.1,color=navy,lw=.9,ls='--',label='Illustrative reserve of 0.10');ax[0,1].set_title('B  |  Required funding reserve');ax[0,1].set_ylabel('Reserve above initial equity / capex');ax[0,1].set_xlabel('Months to mature utilisation');ax[0,1].legend(frameon=False,fontsize=8)
q=be[(be.metric_basis=='PET target')&(be.discount==.11)&(be.debt_fraction==.35)];ax[1,0].plot(q.ramp_months,100*q.minimum_mature_ebitda_ratio,color=navy,marker='D',ms=4,label='Required EBITDA / initial capex')
ax[1,0].axhline(22,color=rust,ls='--',label='22% disclosed target');ax[1,0].axhline(29,color=blue,ls=':',label='29% historical PET');ax[1,0].set_title('C  |  Hurdle conversion');ax[1,0].set_ylabel('Mature EBITDA / capex (%)');ax[1,0].set_xlabel('Months to mature utilisation');ax[1,0].legend(frameon=False,fontsize=8)
for plan,c in [('All now',rust),('Five then five',navy),('One every three months',blue),('Two every six months',slate)]:
 q=r[(r.metric_basis=='PET historical')&(r.ramp_months==12)&(r.plan==plan)];ax[1,1].plot(q.month,q.cumulative_cash,color=c,label=plan)
ax[1,1].axhline(0,color=navy,ls='--',lw=.8);ax[1,1].axhline(-7,color=gold,ls=':',lw=1,label='Sponsor cap 7 units')
ax[1,1].set_xlim(0,156);ax[1,1].set_title('D  |  Ten-site funding envelope');ax[1,1].set_ylabel('Cumulative sponsor cash flow / site capex');ax[1,1].set_xlabel('Months from first investment');ax[1,1].legend(frameon=False,fontsize=7,loc='lower right')
for x in ax.flat:x.grid(axis='y',alpha=.18)
fig.suptitle('Identical mature EBITDA does not imply identical value or funding need',fontsize=14,weight='bold')
save(fig,'imed_underwriting')
