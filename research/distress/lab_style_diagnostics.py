"""Lab-8-inspired RL diagnostics: every seed, performance profile, aggregate
scores, paired improvement, and observed-policy actions. Seed-block intervals
keep the 12 deliberately fixed contexts together; no population-market inference."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import trim_mean
O=Path('results');R=O/'lab_diagnostics';R.mkdir(exist_ok=True);F=Path('figures')
p=pd.read_csv(O/'closure_ppo_results.csv')
q=pd.read_csv(O/'closure_ppo_training.csv')
seeds=sorted(p.seed.unique());contexts=sorted(p.context.unique())
x=p.pivot(index=['seed','context'],columns='policy',values='npv')
full=x['PPO full'].to_numpy().reshape(5,12);masked=x['PPO capacity-masked'].to_numpy().reshape(5,12)
def iqm(a):
 return trim_mean(a.ravel(),.25)
rng=np.random.default_rng(20261230);indices=rng.integers(0,5,(10000,5))
def scores(a,b):
 delta=a-b;return np.array([a.mean(),b.mean(),iqm(a),iqm(b),delta.mean(),(delta>1e-12).mean(),(delta< -1e-12).mean(),(np.abs(delta)<=1e-12).mean()])
base=scores(full,masked);boot=np.stack([scores(full[i],masked[i]) for i in indices])
metric=['full_mean','masked_mean','full_iqm','masked_iqm','paired_mean_gap','paired_strict_improvement','paired_strict_deterioration','paired_tie']
d=pd.DataFrame({'metric':metric,'estimate':base,'seed_block_lo':np.quantile(boot,.025,axis=0),'seed_block_hi':np.quantile(boot,.975,axis=0)})
d.to_csv(R/'aggregate_scores.csv',index=False)
seed=pd.DataFrame(dict(seed=seeds,full=full.mean(axis=1),masked=masked.mean(axis=1),delta=(full-masked).mean(axis=1)));seed.to_csv(R/'every_seed.csv',index=False)
actions=[]
for sd in seeds:
 for masked_flag in [0,1]:
  pol=np.load(O/f'closure_ppo_{sd}_{masked_flag}.npz')['policy']
  for k in contexts:actions.append(dict(seed=sd,context=k,profile=k//3,rho=[0,.5,.9][k%3],policy='Masked' if masked_flag else 'Full',action=int(pol[0,k,0,2])))
pd.DataFrame(actions).to_csv(R/'initial_actions.csv',index=False)
print(d.to_string(index=False));print(seed.to_string(index=False))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#17344A','xtick.color':'#17344A','ytick.color':'#17344A','pdf.fonttype':42})
navy='#17344A';teal='#137D84';grey='#8FA3B2';red='#B54A52'
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.08);fig.savefig(F/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.08)
fig,ax=plt.subplots(1,2,figsize=(7.7,3.1),layout='constrained')
for name,col in [('PPO capacity-masked',grey),('PPO full',teal)]:
 g=q[q.policy==name]
 for _,j in g.groupby('seed'):ax[0].plot(j.transitions/1e6,j.npv,color=col,alpha=.4,lw=.85)
 v=g.groupby('transitions').npv.agg(['mean','min','max']);ax[0].fill_between(v.index/1e6,v['min'],v['max'],color=col,alpha=.17);ax[0].plot(v.index/1e6,v['mean'],color=col,lw=2.3,label='Capacity-aware' if name=='PPO full' else 'Capacity-masked')
exact=pd.read_csv(O/'closure_mdp_results.csv');ev=exact[exact.policy=='Exact financial DP'].npv.mean();ax[0].axhline(ev,c=navy,ls='--',lw=1.2,label='Exact optimum')
ax[0].set(xlabel='Active transitions per fit (millions)',ylabel='Mean NPV (model units)')
ax[0].set_title('A  |  Matched learning curves',loc='left',fontweight='bold',fontsize=10);ax[0].legend(frameon=False,fontsize=8,loc='lower right');ax[0].grid(axis='y',alpha=.16)
gap=(full-masked).mean(axis=0).reshape(4,3)
im=ax[1].imshow(gap,vmin=-.033,vmax=.033,cmap='RdBu',aspect='auto')
for i in range(4):
 for j in range(3):ax[1].text(j,i,f'{gap[i,j]:+.3f}',ha='center',va='center',color='white' if abs(gap[i,j])>.018 else navy,fontsize=9)
ax[1].set_yticks(range(4),['Low / low','Low / high','High / low','High / high']);ax[1].set_xticks(range(3),['0','0.5','0.9']);ax[1].set_xlabel('Demand persistence');ax[1].set_title('B  |  Value of capacity information',loc='left',fontweight='bold',fontsize=10);fig.colorbar(im,ax=ax[1],shrink=.8,label='Full minus masked NPV')
save(fig,'learning_v2');plt.close(fig)
fig,ax=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
for r in seed.itertuples():
 ax[0,0].plot([0,1],[r.masked,r.full],color=grey,lw=1);ax[0,0].scatter([0,1],[r.masked,r.full],c=[grey,teal],s=35)
ax[0,0].set_xticks([0,1],['Masked','Capacity-aware']);ax[0,0].set_ylabel('Seed-average NPV');ax[0,0].set_title('A  |  Every paired training seed',loc='left',fontweight='bold')
for a,c,l in [(masked,grey,'Masked'),(full,teal,'Capacity-aware')]:
 vals=np.sort(a.ravel());ax[0,1].step(vals,1-np.arange(1,61)/60,where='post',c=c,lw=2,label=l)
ax[0,1].set(xlabel='NPV threshold (model units)',ylabel='Fraction exceeding threshold');ax[0,1].set_title('B  |  Performance profile',loc='left',fontweight='bold');ax[0,1].legend(frameon=False)
for i,(name,col) in enumerate([('masked_mean',grey),('full_mean',teal),('masked_iqm',grey),('full_iqm',teal)]):
 row=d.set_index('metric').loc[name];ax[1,0].errorbar(row.estimate,i,xerr=[[row.estimate-row.seed_block_lo],[row.seed_block_hi-row.estimate]],fmt='o',capsize=4,color=col)
ax[1,0].set_yticks(range(4),['Masked mean','Full mean','Masked IQM','Full IQM']);ax[1,0].invert_yaxis();ax[1,0].set_xlabel('NPV (95% seed-block bootstrap intervals)');ax[1,0].set_title('C  |  Mean and interquartile mean',loc='left',fontweight='bold')
vv=d.set_index('metric').loc[['paired_strict_improvement','paired_tie','paired_strict_deterioration']];ax[1,1].bar(range(3),vv.estimate*100,color=[teal,grey,red]);ax[1,1].set_xticks(range(3),['Improved','Tied','Worse']);ax[1,1].set_ylabel('Paired seed-context outcomes (%)');ax[1,1].set_title('D  |  Did additional information help?',loc='left',fontweight='bold')
for i,h in enumerate(vv.estimate*100):ax[1,1].text(i,h+1,f'{h:.1f}%',ha='center')
ax[1,1].set_ylim(0,max(vv.estimate*100)+12)
save(fig,'lab_performance_profile')
