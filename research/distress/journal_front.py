"""Regenerate six report figures from frozen estimates, preserving plotted quantities.
Run from any directory with NumPy, pandas, SciPy and Matplotlib. No training or network.
"""
from pathlib import Path
import re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from scipy.optimize import brentq
D=Path(__file__).resolve().parent/'results'
S=D.parent.parent.parent/'results/study'
O=D/'journal_front';O.mkdir(exist_ok=True)
navy='#18334D';teal='#087C78';rust='#BD5C3B';muted='#7C9BAE'
font='Times New Roman'
if font not in {f.name for f in font_manager.fontManager.ttflist}:font='STIXGeneral'
mpl.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':navy,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42,'legend.frameon':False,'figure.dpi':120})
def make(w=488,h=168):
    return plt.figure(figsize=(w/72,h/72))
def lab(ax,l):
    ax.text(0,1.035,'('+l+')',transform=ax.transAxes,fontweight='bold',fontsize=9.5,va='bottom')
def save(fig,name):
    fig.savefig(O/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def err(ax,x,i,col,marker):
    ax.errorbar(x['mean'],i,xerr=[[x['mean']-x.lo],[x.hi-x['mean']]],color=col,lw=1.3,fmt=marker,ms=4.7,mfc=col if marker=='o' else 'white',capsize=2.5)
# Historical closure, forecast comparison.
fig=make(h=170);a=fig.add_axes([.145,.21,.39,.68]);b=fig.add_axes([.67,.21,.302,.68])
m=pd.read_csv(D/'matched_summary.csv').query("cohort=='all'").set_index('metric')
t=pd.read_csv(D/'sensitivity.csv').query("subset=='all'").set_index('metric')
rows=[m.loc['vol_DID'],t.loc['trend_adjusted_volume'],m.loc['revenue_DID'],m.loc['margin_DID'],t.loc['trend_adjusted_margin']]
for i,r in enumerate(rows):err(a,r,i,teal if i in (0,2,3) else rust,'o' if i in (0,2,3) else 's')
a.axvline(0,color=muted,ls='--',lw=.8,zorder=0)
a.set(yticks=range(5),yticklabels=['Discharges','With trend','Revenue','Margin','With trend'],ylim=(4.5,-.5),xlim=(-10.5,16),xticks=range(-10,16,5),xlabel='Relative change (log points or pp)')
r=pd.read_csv(D/'forecast_comparison.csv').query("test_year=='all'").set_index('model').mae_pp
for k,c,mk,n in [('ridge',rust,'s','Ridge'),('hgb',teal,'o','Boosting')]:
    v=[r[k+'_'+x] for x in ['own','network']]
    b.plot([0,1],v,marker=mk,color=c,lw=1.5,ms=4)
    for i,y in enumerate(v):b.text(i,y+.025,f'{y:.3f}',ha='center',va='bottom',fontsize=8.3)
    b.text(.5,np.mean(v)-.063,n,ha='center',fontsize=8.5)
b.axhline(r.zero_change,color=muted,lw=.8,ls='--')
b.text(.5,r.zero_change-.058,f'No change: {r.zero_change:.3f}',ha='center',fontsize=8.5)
b.set(xlim=(-.23,1.23),xticks=[0,1],xticklabels=['Own','+ Local'],ylim=(8.10,8.77),ylabel='Forecast error (pp)')
lab(a,'a');lab(b,'b');save(fig,'closure')
# Curve values are archived directly, independently verify crossing and endpoints.
fig=make(h=175);a=fig.add_axes([.098,.20,.368,.69]);b=fig.add_axes([.622,.20,.35,.69])
curve=pd.read_csv(D/'distribution/curve.csv');ref=pd.read_csv(D/'audit_value/mechanism.csv')
for action,col,label,style,mark in [(0,muted,'Wait',':','^'),(1,teal,'Expand A','-','o'),(2,rust,'Expand B','--','s')]:
    d=curve[curve.action==action]
    for ax,c in [(a,'served'),(b,'contribution')]:
        np.testing.assert_allclose(d[c].iloc[-1],ref.loc[action,c],atol=1e-10)
        ax.plot(d.load,d[c],ls=style,color=col,label=label,lw=1.5)
        ax.plot(d.load.iloc[-1],d[c].iloc[-1],marker=mark,color=col,ms=4)
for ax in [a,b]:
    ax.set(xlim=(0,.51),xticks=np.linspace(0,.5,6),xlabel='Displaced workload (units)')
a.set(ylim=(0,.475),ylabel='Workload served (units)');a.legend(loc='upper left',handlelength=2.1)
b.set(ylim=(-.023,.045),ylabel='Operating contribution',yticks=[-.02,0,.02,.04]);b.axhline(0,c=muted,ls=':',lw=.7)
aa=curve[curve.action==1];bb=curve[curve.action==2]
delta=bb.contribution.to_numpy()-aa.contribution.to_numpy()
cut=brentq(lambda x:np.interp(x,aa.load,delta),.30,.36)
assert .329<cut<.330
y=np.interp(cut,aa.load,aa.contribution)
b.plot(cut,y,'o',ms=3.5,mfc='white',mec=navy)
b.annotate(f'Equal at {cut:.3f}',(cut,y),(.21,.036),fontsize=8.5,arrowprops=dict(arrowstyle='-',color=navy,lw=.7))
lab(a,'a');lab(b,'b');save(fig,'mechanism')
# PPO reproduction. Retain original reference landmarks and 4096-step binning.
fig=make(h=157);a=fig.add_axes([.09,.22,.49,.66]);b=fig.add_axes([.705,.22,.26,.66])
ends=np.arange(4096,131073,4096);means=[]
for seed in range(11,16):
    x,y=np.array(re.findall(r'global_step=(\d+), episodic_return=\[\s*([\d.]+)\]',(S/f'raw/pendulum-{seed}.log').read_text()),float).T
    means.append([y[(x>e-4096)&(x<=e)].mean() for e in ends])
means=np.array(means)
a.fill_between(ends/1000,means.min(0),means.max(0),color=teal,alpha=.15,lw=0)
a.plot(ends/1000,means.T,color=teal,alpha=.32,lw=.55)
a.plot(ends/1000,means.mean(0),color=teal,lw=1.5,label='Local PPO, five seeds')
g=pd.read_csv(S/'landmarks.csv')
np.testing.assert_allclose([means[:,ends==v].mean() for v in g.step],g.local_mean)
a.plot(g.step/1000,g.paper_approx,'D',c=rust,ms=4,label='Schulman et al., Fig. 3')
a.set(xlim=(0,135),ylim=(0,1060),xticks=[0,32,64,96,128],yticks=[0,250,500,750,1000],xlabel='Environment steps (thousands)',ylabel='Episode return')
a.legend(loc='lower right',handlelength=1.5)
g=pd.read_csv(S/'replication.csv')
for i,r in enumerate(g.itertuples()):
    b.hlines(i,900,r.last100,color=teal,lw=1.3)
    b.plot(r.last100,i,'o',color=teal,ms=4.2)
    b.text(1055,i,f'{r.last100:.2f}',va='center',ha='right',fontsize=8.5)
b.set(xlim=(895,1060),ylim=(4.5,-.5),xticks=[900,950,1000],yticks=range(5),yticklabels=[f'Seed {s}' for s in g.seed],xlabel='Last 100 episodes: mean return')
lab(a,'a');lab(b,'b');save(fig,'replication')
# Event study trajectories.
fig=make(h=188);a=fig.add_axes([.11,.20,.35,.69]);b=fig.add_axes([.61,.20,.35,.69])
d=pd.read_csv(D/'event_trajectory.csv')
for ax,metric,col,label,l in [(a,'discharges',teal,'Discharge growth (log points)','a'),(b,'margin',rust,'Operating margin change (pp)','b')]:
    g=d[d.metric==metric];x=g.relative_year
    ax.axvspan(-2.25,-.5,color='#E9EDF0');ax.axhline(0,color=muted,ls='--',lw=.8)
    ax.errorbar(x,g['mean'],yerr=[g['mean']-g.lo,g.hi-g['mean']],color=col,fmt='o-',capsize=2.8,lw=1.6,ms=4.5)
    ax.set(xticks=x,xticklabels=['-2','-1','0','+1','+2'],xlabel='Fiscal year relative to closure',ylabel=label)
    ax.text(.16,.93,'Pre-closure',transform=ax.transAxes,fontsize=8.5)
    lab(ax,l)
save(fig,'event_dynamics')
# Single-column accounting conversion. Labels shortened only.
fig=make(w=211,h=121);ax=fig.add_axes([.405,.235,.57,.72])
R=D/'investment_indicators'
s=pd.read_csv(R/'accounting_summary.csv').query("cohort=='all'").set_index('metric')
q=pd.read_csv(R/'pretrend_sensitivity.csv').query("cohort=='all'").set_index('metric')
rows=[('Discharges',s.loc['volume'],teal),('Revenue',s.loc['revenue'],navy),('Revenue/discharge',s.loc['revenue_intensity'],rust),('Expense/discharge',s.loc['expense_intensity'],muted),('Trend-adj. rev./disc.',q.loc['adjusted_intensity'],navy)]
for i,(name,r,c) in enumerate(rows):err(ax,r,i,c,'o' if i<4 else 's')
ax.set(yticks=range(5),yticklabels=[x[0] for x in rows],xlabel='Relative change (log points)',xlim=(-15,16),xticks=[-10,0,10],ylim=(4.5,-.5))
ax.axvline(0,color=muted,ls='--',lw=.75,zorder=0);save(fig,'investment_conversion')
# Learning curves and 12-context capacity value.
fig=make(w=458,h=180);a=fig.add_axes([.105,.20,.40,.69]);b=fig.add_axes([.665,.20,.23,.69]);cax=fig.add_axes([.92,.28,.023,.52])
p=pd.read_csv(D/'closure_ppo_results.csv')
q=pd.read_csv(D/'closure_ppo_training.csv')
for name,col,label in [('PPO capacity-masked',muted,'Capacity-masked'),('PPO full',teal,'Capacity-aware')]:
    g=q[q.policy==name]
    for _,j in g.groupby('seed'):a.plot(j.transitions/1e6,j.npv,color=col,alpha=.4,lw=.7)
    v=g.groupby('transitions').npv.agg(['mean','min','max'])
    a.fill_between(v.index/1e6,v['min'],v['max'],color=col,alpha=.16)
    a.plot(v.index/1e6,v['mean'],color=col,lw=1.7,label=label)
exact=pd.read_csv(D/'closure_mdp_results.csv');val=exact[exact.policy=='Exact financial DP'].npv.mean()
a.axhline(val,color=navy,ls='--',lw=1,label='Exact optimum')
a.set(xlabel='Active transitions per fit (millions)',ylabel='Mean NPV (model units)')
a.legend(loc='lower right',handlelength=1.8);a.grid(axis='y',alpha=.14)
x=p.pivot(index=['seed','context'],columns='policy',values='npv')
gap=(x['PPO full']-x['PPO capacity-masked']).to_numpy().reshape(5,4,3).mean(0)
im=b.imshow(gap,vmin=-.033,vmax=.033,cmap='RdBu',aspect='auto')
for i in range(4):
    for j in range(3):b.text(j,i,f'{gap[i,j]:+.3f}',ha='center',va='center',color='white' if abs(gap[i,j])>.018 else navy,fontsize=8.5)
b.set(yticks=range(4),yticklabels=['Low / low','Low / high','High / low','High / high'],xticks=range(3),xticklabels=['0','0.5','0.9'],xlabel='Demand persistence')
cb=fig.colorbar(im,cax=cax,ticks=[-.03,0,.03]);cb.ax.set_yticklabels(['-.03','0','.03']);cb.ax.tick_params(labelsize=8.2)
lab(a,'a');lab(b,'b');save(fig,'learning_v2')
print('Regenerated six figures with',font)


