from pathlib import Path
import json,pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('results');c=json.loads((O/'nhs_calibration.json').read_text())
x=pd.read_csv(O/'nhs_transfer.csv').groupby(['transfer','method']).npv.mean().unstack()
y=pd.read_csv(O/'nhs_retrained'/'closure_ppo_results.csv').groupby('policy').npv.mean()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
fig,ax=plt.subplots(1,2,figsize=(7.15,3.2),layout='constrained')
ax[0].bar([0,1],[.288356,.556885],.35,color='#7C9BAE',label='US development')
ax[0].bar([.4,1.4],c['occ'],.35,color='#087C78',label='NHS 2023–26')
ax[0].set_xticks([.2,1.2],['25th percentile','75th percentile']);ax[0].set_ylim(0,1.06);ax[0].set_ylabel('Occupied / available beds');ax[0].set_title('a  External capacity distribution',loc='left');ax[0].legend(frameon=False,fontsize=8)
order=['US original','NHS both'];idx=np.arange(2)
for i,(name,col) in enumerate([('Exact financial DP','#18334D'),('Frozen PPO full','#BD5C3B'),('Frozen PPO masked','#7C9BAE')]):
 ax[1].bar(idx+(i-1)*.20,[x.loc[k,name] for k in order],.19,color=col,label=name)
ax[1].scatter(1.29,y['PPO full'],marker='D',s=64,color='#087C78',label='NHS-retrained full PPO')
ax[1].axhline(0,color='#9CA9B3',lw=.9);ax[1].set_xticks(idx,['US calibration','NHS calibration']);ax[1].set_ylabel('Incremental NPV (units)');ax[1].set_title('b  Frozen policy fails under transfer',loc='left');ax[1].legend(frameon=False,fontsize=7,loc='best')
fig.savefig('figures/transfer.pdf',bbox_inches='tight',pad_inches=.12);fig.savefig('figures/transfer.png',dpi=280,bbox_inches='tight',pad_inches=.12)
