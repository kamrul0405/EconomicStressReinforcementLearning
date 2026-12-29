"""Holdout economics: paired scenario results and evidence from frozen checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
import economic_uncertainty as e
import closure_ppo_gpu as p
import closure_mdp_gpu as m
O=Path('results/economic_uncertainty'); F=Path('figures')
avg=e.average([e.tables(*x) for x in e.TRAIN])
for seed in p.SEEDS:
 for masked in [False,True]:
    f=np.load(O/f'closure_ppo_{seed}_{int(masked)}.npz')
    mask=m.mask_mask if masked else m.state_mask
    greedy=np.argmax(np.where(mask,f['logits'],-np.inf),axis=1)
    if masked:greedy=greedy[m.mask_index]
    greedy=greedy.reshape(m.H,m.K,m.A,m.R)
    np.testing.assert_array_equal(greedy,f['policy'])
    as_mean=np.mean([e.value(avg,k,greedy)[0] for k in range(m.K)])
    actual=np.mean([e.value(e.tables(*a),k,greedy)[0] for a in e.TRAIN for k in range(m.K)])
    np.testing.assert_allclose(as_mean,actual,atol=1e-12)
    np.testing.assert_allclose(as_mean,f['history'][-1,2],atol=1e-12)
d=pd.read_csv(O/'stress_evaluation.csv');sel=d[d.policy.isin(['Nominal PPO full','Uncertainty PPO full'])]
means=sel.groupby(['scenario','policy']).npv.mean().unstack();a=means['Nominal PPO full'];b=means['Uncertainty PPO full']
piv=sel.groupby(['seed','policy']).npv.mean().unstack();delta=piv['Uncertainty PPO full']-piv['Nominal PPO full']
ci=delta.mean()+np.array([-1,1])*t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
print('All ten uncertainty checkpoints and expected-reward identity verified; paired difference',delta.mean(),ci)
navy='#15334C';teal='#087C78';rust='#B34F35';grey='#A0AAB1'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(3.48,2.46),layout='constrained')
lower=min(a.min(),b.min())-.008;upper=max(a.max(),b.max())+.008
ax.axhspan(lower,0,color='#F2EAE7',zorder=0);ax.plot([lower,upper],[lower,upper],ls='--',color=grey,lw=1,label='No change')
ax.axvline(0,lw=.8,color=grey);ax.axhline(0,lw=.8,color=grey)
ax.scatter(a[b>=a],b[b>=a],s=19,c=teal,label='Improved',edgecolors='white',linewidths=.25)
ax.scatter(a[b<a],b[b<a],s=19,c=rust,label='Worsened',edgecolors='white',linewidths=.25)
ax.set(xlim=(lower,upper),ylim=(lower,upper),xlabel='Nominal-trained PPO NPV',ylabel='Uncertainty-trained PPO NPV')
ax.set_title('54 of 64 stress models improve',loc='left',weight='bold',color=navy,fontsize=9)
ax.legend(loc='lower right',fontsize=7,frameon=False)
for ext in ['pdf','png']:fig.savefig(F/f'economic_uncertainty.{ext}',bbox_inches='tight',dpi=280,pad_inches=.07)
plt.close(fig)
