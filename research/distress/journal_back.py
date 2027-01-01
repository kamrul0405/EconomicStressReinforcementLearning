"""Journal-style vector redraw of Figures 7–13 using saved experiment outputs.
No input, policy or statistical estimate is changed."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import numpy as np

D=Path(__file__).resolve().parent/'results'
O=D/'journal_back'; O.mkdir(exist_ok=True)
family='Times New Roman' if any(f.name=='Times New Roman' for f in fm.fontManager.ttflist) else 'STIXGeneral'
navy,teal,rust,muted,blue='#18334D','#087C78','#B54E32','#7C9BAE','#516EAA'
mpl.rcParams.update({'font.family':family,'mathtext.fontset':'stix','font.size':10,
    'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'text.color':navy,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#63798A',
    'axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,
    'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':9.6,
    'legend.frameon':False,'pdf.fonttype':42,'axes.unicode_minus':False,
    'figure.facecolor':'white','axes.facecolor':'white'})
def grid(ax,axis='y'):
    ax.grid(axis=axis,alpha=.16,lw=.6);ax.set_axisbelow(True)
def zero(ax,axis='y'):
    if axis=='y': ax.axhline(0,c=muted,lw=.8,ls='--',zorder=0)
    else: ax.axvline(0,c=muted,lw=.8,ls='--',zorder=0)
def finish(fig,name):
    fig.savefig(O/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    fig.savefig(O/(name+'.png'),dpi=200)
    plt.close(fig)
def panels(axs):
    for ax,l in zip(axs,'abc'):
        ax.text(-.12,1.045,f'({l})',transform=ax.transAxes,fontsize=12,weight='bold')
def make2(height=2.8):
    fig,ax=plt.subplots(1,2,figsize=(6.75,height))
    fig.subplots_adjust(left=.105,right=.975,bottom=.23,top=.89,wspace=.37)
    panels(ax)
    return fig,ax

d=pd.concat([pd.read_csv(D/'closure_mdp_results.csv'),pd.read_csv(D/'closure_ppo_results.csv')])
g=d.groupby('policy')[['npv','fulfilment']].mean()
f,ax=make2(2.95)
for label,c,mk,short in [('PPO full',teal,'o','PPO full'),('PPO capacity-masked',muted,'s','PPO masked'),('Exact financial DP',navy,'*','Financial DP'),('No response',rust,'D','No response'),('Immediate A then B',blue,'^','Immediate'),('Service-max DP','#775D47','v','Service DP')]:
    r=g.loc[label]
    ax[0].scatter(100*r.fulfilment,r.npv,color=c,marker=mk,s=44,label=short,zorder=4)
ax[0].set(xlabel='Discounted workload served (%)',ylabel='Incremental NPV (units)')
ax[0].set_ylim(.014,.096);grid(ax[0]);ax[0].legend(ncol=2,loc='upper center',handletextpad=.2,columnspacing=.55,fontsize=9.2)
h=d[d.context==11].groupby('policy')[['npv_A','npv_B']].mean()
labels=['No response','Immediate A then B','PPO full','Exact financial DP']
x=np.arange(4)
ax[1].bar(x-.17,h.loc[labels,'npv_A'],.32,color=rust,label='A: 60% of demand')
ax[1].bar(x+.17,h.loc[labels,'npv_B'],.32,color=teal,label='B: 40% of demand')
ax[1].set(xticks=x,xticklabels=['No\nresponse','Immediate','PPO','Exact DP'],ylabel='Receiver NPV (units)',ylim=(-.045,.06))
ax[1].legend(loc='upper right',handlelength=1.2);zero(ax[1]);grid(ax[1])
finish(f,'redistribution')

c=pd.read_csv(D/'liquidity/shortfall_curves.csv')
d=pd.read_csv(D/'liquidity/reserve_constrained_dp.csv')
f,ax=make2(2.65); f.subplots_adjust(bottom=.22,top=.90,wspace=.45)
k=c[c.context==11].groupby(['reserve','policy'])[['shortfall_probability','positive_npv_shortfall_probability']].mean().reset_index()
for name,col,ls in [('PPO full',rust,'-'),('Fixed plan',navy,'--'),('No response',muted,':')]:
    g=k[k.policy==name]
    ax[0].step(g.reserve,g.shortfall_probability*100,where='post',lw=1.6,color=col,ls=ls,label=name)
g=k[k.policy=='PPO full']
ax[0].fill_between(g.reserve,0,100*g.positive_npv_shortfall_probability,step='post',alpha=.21,color=rust,label='PPO: shortfall & NPV>0')
ax[0].axvline(.1,color=navy,ls=':',lw=.7)
p=g.loc[np.isclose(g.reserve,.1)].iloc[0]
ax[0].plot(.1,100*p.shortfall_probability,'o',color=rust,ms=4)
ax[0].annotate(f'{100*p.shortfall_probability:.1f}% shortfall\n{100*p.positive_npv_shortfall_probability:.1f}% & NPV>0',(.1,100*p.shortfall_probability),(.155,81),arrowprops=dict(arrowstyle='-',color=navy,lw=.65),fontsize=9.4)
ax[0].set(xlim=(0,.3),ylim=(0,103),xticks=[0,.1,.2,.3],ylabel='Weighted path probability (%)',xlabel='Initial reserve (units)')
ax[0].legend(loc='lower right',handlelength=1.2,handletextpad=.3,fontsize=9.3);grid(ax[0])
g=d[(d.context==11)&(d.step==.001)]
g2=d[(d.context==11)&(d.step==.002)]
ax[1].axvspan(0,.08,color=muted,alpha=.18,label='No feasible policy')
ax[1].step(g.reserve,g.npv,where='post',color=teal,lw=1.8,label='Feasible exact DP')
ax[1].step(g2.reserve,g2.npv,where='post',color=rust,ls=':',lw=1.3,label='Coarser grid')
ax[1].axhline(g.npv.max(),color=navy,ls='--',lw=.8,label='Unconstrained')
for x,y in [(x,g.loc[np.isclose(g.reserve,x),'npv'].iloc[0]) for x in [.1,.15]]:
    ax[1].scatter(x,y,color=teal,s=22,zorder=6)
ax[1].set(xlim=(0,.3),ylim=(-.0005,.0102),xticks=[0,.1,.2,.3],yticks=[0,.004,.008],xlabel='Initial reserve (units)',ylabel='Incremental NPV (units)')
ax[1].legend(loc='lower right',handlelength=1.2,fontsize=9.4);grid(ax[1])
finish(f,'liquidity_risk')

f,ax=plt.subplots(figsize=(3.24,1.88))
f.subplots_adjust(left=.19,right=.965,top=.94,bottom=.27)
q=pd.read_csv(D/'audit_value/quality.csv').query("market=='US'").groupby(['site','accuracy']).value.mean()
b=pd.read_csv(D/'audit_value/boundaries.csv').query("market=='US' and site=='B'").iloc[0]
pct=lambda v:100*(v-b.blind)/(b.full-b.blind)
for site,col,ls in [('A',rust,'--'),('B',teal,'-')]:
    y=q.loc[site];ax.plot(y.index*100,pct(y),ls=ls,color=col,lw=1.65)
ax.axhline(pct(b.delayed),color=navy,ls=':',lw=1.1)
ax.scatter(b.accuracy_to_beat_delayed*100,pct(b.delayed),color=navy,s=20,zorder=5)
ax.text(51,57,'Both later',fontsize=9)
ax.text(80,67,'B now',fontsize=9)
ax.text(87,18,'A now',fontsize=9)
ax.set(xlim=(50,100),ylim=(-2,82),xticks=[50,60,70,80,90,100],yticks=[0,25,50,75],xlabel='Early report accuracy (%)',ylabel='Gain recovered (%)')
grid(ax)
finish(f,'accuracy')

c=json.loads((D/'nhs_calibration.json').read_text())
x=pd.read_csv(D/'nhs_transfer.csv').groupby(['transfer','method']).npv.mean().unstack()
y=pd.read_csv(D/'nhs_retrained/closure_ppo_results.csv').groupby('policy').npv.mean()
f,ax=make2(2.82)
ax[0].bar([-.18,.82],[.288356,.556885],.34,color=muted,label='US development')
ax[0].bar([.18,1.18],c['occ'],.34,color=teal,label='NHS 2023–26')
ax[0].set(xticks=[0,1],xticklabels=['25th percentile','75th percentile'],ylim=(0,1.30),yticks=np.arange(6)*.2,ylabel='Occupied / available beds')
ax[0].legend(loc='upper left',ncol=2,fontsize=9.4,handlelength=1.1,handletextpad=.3,columnspacing=.5);grid(ax[0])
order=['US original','NHS both'];idx=np.arange(2)
for i,(name,col,short) in enumerate([('Exact financial DP',navy,'Exact DP'),('Frozen PPO full',rust,'Frozen PPO full'),('Frozen PPO masked',muted,'Frozen PPO masked')]):
    ax[1].bar(idx+(i-1)*.2,[x.loc[v,name] for v in order],.19,color=col,label=short)
ax[1].scatter(1.35,y['PPO full'],marker='D',s=34,color=teal,label='NHS-retrained PPO')
ax[1].set(xticks=idx,xticklabels=['US','NHS England'],ylabel='Incremental NPV (units)',ylim=(-.075,.115),xlim=(-.5,1.55))
zero(ax[1]);grid(ax[1]);ax[1].legend(ncol=2,loc='upper center',fontsize=9,handlelength=1.1,columnspacing=.5,handletextpad=.3)
finish(f,'transfer')

z=pd.read_csv(D/'access_floor/fees.csv').query("market=='US' and deploy==.1 and extra==.34 and build==.08").set_index('floor')
f,ax=plt.subplots(figsize=(3.35,1.83))
f.subplots_adjust(left=.21,right=.97,top=.79,bottom=.26)
for i,key in enumerate(['none','pooled','context']):
    row=z.loc[key];lo=row.lower*1000;hi=row.upper*1000
    assert row.best_single=='B' and lo<hi
    ends=[0,lo,hi,2.23]
    for a,b,col in zip(ends[:-1],ends[1:],[navy,teal,'#D7E1E7']):
        ax.barh(i,b-a,left=a,height=.60,color=col)
ax.axvline(1.5,ls='--',lw=1.1,c=rust)
ax.set(yticks=range(3),yticklabels=['None','Pooled','Each case'],xlim=(0,2.23),ylim=(2.55,-.55),xticks=[0,.5,1,1.5,2],xlabel='Fee per site (units × 1,000)')
ax.legend(handles=[Patch(color=c,label=l) for c,l in [(navy,'Both'),(teal,'B only'),('#D7E1E7','Neither')]],loc='lower left',bbox_to_anchor=(0,1.04),ncol=3,handlelength=.8,handletextpad=.3,columnspacing=.7,fontsize=9.1)
finish(f,'report_menu')

z=pd.read_csv(D/'network_risk/sensitivity.csv').query("service=='MRI' and period=='pooled' and baseline=='use' and credit==.6 and mask==7 and other_mask==28")
f,ax=plt.subplots(figsize=(3.35,1.83))
f.subplots_adjust(left=.16,right=.97,top=.95,bottom=.26)
for method,col,marker,shift,label in [('ppo',rust,'o',-.06,'PPO'),('fitted',teal,'s',.06,'Fitted Q')]:
    g=z[z.method==method].sort_values('months')
    assert len(g)==7
    ax.errorbar(g.months+shift,g.pct,yerr=[g.pct-g.low,g.high-g.pct],marker=marker,c=col,label=label,ms=3.6,capsize=2,lw=1.25)
ax.set(xlim=(-.3,6.3),ylim=(-10.5,20),xlabel='Months of extra use after expiry',ylabel='Gain (%)',xticks=range(7),yticks=[-10,0,10,20])
zero(ax);grid(ax);ax.legend(ncol=2,loc='upper left',fontsize=9,handlelength=.9,columnspacing=.6)
finish(f,'residual')

S=D/'scarcity/feed'
# Fixed point geometry gives separate gutters to the left of panels b and c.
# The long MRI/CT method labels and the vertical saving-axis label cannot
# intrude into the adjoining plot. Preserve the original total print height.
f=plt.figure(figsize=(6.8,2.51))
W,H=6.8*72,2.51*72
axs=[f.add_axes([left/W,43.5/H,width/W,115.0/H])
     for left,width in [(40,90),(213,106),(383,96)]]
panels(axs);a,b,c=axs
v=pd.read_csv(S/'cross_attribution.csv').groupby('persistence')[['information','algorithm']].mean().loc[['0.0','0.5','0.9','all']]
p=v.information/v.sum(axis=1)*100
a.barh(range(4),p,color=navy,height=.59)
a.barh(range(4),100-p,left=p,color='#D7E1E7',height=.59)
for j,u in enumerate(p):a.text(4,j,f'{u:.1f}',va='center',color='white',fontsize=10)
a.set(yticks=range(4),yticklabels=['0','0.5','0.9','All'],ylim=(3.55,-.54),xlim=(0,100),xticks=[0,50,100],xlabel='Share attributable\nto information (%)',ylabel='Persistence')
zero(b,'x')
z=pd.read_csv(S/'cross_control.csv')
for j,(s,k) in enumerate([(s,k) for s in ['MRI','CT'] for k in ['ppo','fitted','rule']]):
    q=z[(z.service==s)&(z.method==k)&(z.variable=='buy')&(z['mode']=='matched')].iloc[0]
    pos=5-j+.4*(j<3);col={'ppo':navy,'fitted':rust,'rule':muted}[k]
    b.errorbar(q.change,pos,xerr=[[q.change-q.low],[q.high-q.change]],c=col,fmt='o',capsize=2,lw=1.1,ms=3.4)
b.axhline(2.7,c='#D7E1E7',lw=.7)
b.set(yticks=[5.4,4.4,3.4,2,1,0],yticklabels=['MRI PPO','Fitted Q','Rule','CT PPO','Fitted Q','Rule'],xlim=(-43,83),ylim=(-.65,6.05),xticks=[-40,0,40,80],xlabel='Commitments (%)\nEarly vs late')
b.tick_params(axis='y',labelsize=9.6,pad=1,length=0)
zero(c)
c.axvline(.6,c=muted,ls='--',lw=.8)
for s,col,mk in [('MRI',teal,'o'),('CT',rust,'s')]:
    g=z[(z.service==s)&(z['mode']=='matched')].pivot(index='method',columns='variable',values='early')
    x=np.linspace(.45,.75,301)
    cash=lambda k:g.loc[k,'bill']+(x-.6)*g.loc[k,'rent']
    y=100*(1-cash('ppo')/cash('fitted'))
    c.plot(x,y,c=col,lw=1.5)
    c.scatter(x[::150],y[::150],marker=mk,s=15,c=col,zorder=4)
    c.text(.466,y[0]+(.09 if s=='MRI' else -.14),s,fontsize=9.6)
c.set(xlim=(.432,.768),ylim=(-2.3,2.35),xticks=[.45,.60,.75],xticklabels=['.45','.60','.75'],yticks=[-2,0,2],xlabel='Monthly rental price',ylabel='PPO saving vs fitted Q (%)')
grid(c)
finish(f,'cross_policy')
print('Wrote seven vector figures:',family)

