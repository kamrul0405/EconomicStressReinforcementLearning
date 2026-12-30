from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
R=Path('results');F=Path('figures')
navy='#172B45';blue='#2A6D9C';slate='#738DA6';rust='#B64A43';gold='#C18A38'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'text.color':'#191919','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C3CFD9','axes.titleweight':'bold','axes.titlelocation':'left','savefig.dpi':300})
d=pd.read_csv(R/'route_signal/summary.csv');n=pd.read_csv(R/'route_noise/comparison.csv');h=float(n.hidden_npv.iloc[0]);low=n.mean_npv.iloc[0];hi=n.mean_npv.iloc[-1];noise_threshold=(h-low)/(hi-low);ct=(h-n.clean_trained_npv.iloc[0])/(n.clean_trained_npv.iloc[-1]-n.clean_trained_npv.iloc[0])
print('thresholds',ct,noise_threshold)
d2=pd.read_csv(R/'route_noise/evaluation.csv.gz')
ps=pd.read_csv(R/'route_signal/paired_seeds.csv');small=ps[ps.budget_mult==5][['seed','hidden','signal_0','signal_100','signal_75']]
p=d2[d2.family=='ppo'].groupby(['seed','accuracy']).npv.mean().unstack(-1).reset_index().merge(small,on='seed')
p['noise_threshold']=(p.hidden-p[0.])/(p[1.]-p[0.]);p['noise_at_50_minus_hidden']=p[.5]-p.hidden;p.to_csv(R/'route_noise/paired_seeds.csv',index=False)
pd.DataFrame([dict(clean_threshold=ct,noise_aware_threshold=noise_threshold,hidden_npv=h,noise_0=low,noise_100=hi)]).to_csv(R/'route_noise/thresholds.csv',index=False)
def save(fig,name):
 for ext in ['pdf','png']: fig.savefig(F/(name+'.'+ext),bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
def draw(ax,compact=False):
 ax.plot(n.accuracy*100,n.clean_trained_npv,label='Clean trained',c=rust,marker='o',ms=3)
 ax.plot(n.accuracy*100,n.mean_npv,label='50%-noise trained',c=blue,marker='s',ms=3)
 ax.axhline(h,c=navy,ls='--',lw=1.1,label='No signal')
 for v,c in [(ct,rust),(noise_threshold,blue)]:
  ax.axvline(v*100,c=c,ls=':',lw=.8,alpha=.8)
 ax.set_xlabel('Correct routing signal (%)');ax.set_ylabel('Mean simulated NPV');ax.grid(axis='y',alpha=.20)
 ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.set_ylim(.0585,.0671)
 ax.legend(loc='upper left',frameon=False,fontsize=(6.5 if compact else 8))
 ax.annotate('40%',(noise_threshold*100,h),xytext=(noise_threshold*100-16,h-.0011),color=blue,fontsize=(7 if compact else 9),arrowprops=dict(arrowstyle='-',color=blue,lw=.7))
 ax.annotate('57%',(ct*100,h),xytext=(ct*100+3,h-.0016),color=rust,fontsize=(7 if compact else 9),arrowprops=dict(arrowstyle='-',color=rust,lw=.7))
plt.rcParams.update({'font.size':8})
fig,ax=plt.subplots(figsize=(3.75,2.4),layout='constrained');draw(ax,True);save(fig,'route_signal_compact')
plt.rcParams.update({'font.size':10})
fig,ax=plt.subplots(1,2,figsize=(10.1,3.5),layout='constrained');draw(ax[0]);ax[0].set_title('A  |  Signal reliability changes the decision')
by=pd.read_csv(R/'route_signal/by_route.csv');b=by[(by.budget_mult==5)&(by.family=='ppo')].pivot(index='share_A',columns='method',values='npv')
ax[1].plot(b.index*100,b.signal_100-b.hidden,c=blue,marker='s',label='Correct',ms=4)
ax[1].plot(b.index*100,b.signal_0-b.hidden,c=rust,marker='o',label='Wrong adjacent bin',ms=4)
ax[1].axhline(0,color=navy,ls='--',lw=1);ax[1].set_ylabel('NPV increment vs hidden PPO');ax[1].set_xlabel('True initial workload share routed to A (%)');ax[1].set_title('B  |  Correct observation is not uniformly valuable');ax[1].legend(frameon=False);ax[1].grid(axis='y',alpha=.20)
save(fig,'route_signal_full')
