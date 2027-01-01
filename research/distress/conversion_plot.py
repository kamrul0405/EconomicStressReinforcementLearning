"""Compact visual of historical growth conversion; deterministic replay from summary."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
O=Path('results/conversion')
s=pd.read_csv(O/'summary.csv')
r=s[s.group.isin(['facility','non-growing comparison'])]
fig,ax=plt.subplots(figsize=(7.5,3.3))
for i,(name,color) in enumerate([('facility','#2A6D9C'),('non-growing comparison','#B64A43')]):
    d=r[r.group==name].set_index('level').loc[['CAH','STH']]
    y=np.arange(2)+(i-.5)*.34
    ax.barh(y,d.loss_rate*100,height=.30,color=color,label='Discharges grew >5%' if i==0 else 'Discharges did not grow')
    ax.errorbar(d.loss_rate*100,y,xerr=[(d.loss_rate-d.lo)*100,(d.hi-d.loss_rate)*100],fmt='none',c='#142944',capsize=3)
    for yc,rate,n in zip(y,d.loss_rate,d.n):
        ax.text(rate*100+5,yc,f'{rate:.1%}  (n={n:,})',fontsize=9,va='center')
ax.set(yticks=np.arange(2),yticklabels=['Critical access','Short-term'],xlim=(0,76),xlabel='Hospital-year transitions losing >1 percentage point of operating margin (%)')
ax.invert_yaxis()
ax.spines[['right','top']].set_visible(False)
ax.legend(loc='upper right',bbox_to_anchor=(1,1.28),ncol=2,frameon=False)
ax.set_title('Growth is helpful, but does not guarantee margin conversion',loc='left',fontweight='bold',color='#142944',pad=24)
fig.tight_layout()
fig.savefig(O/'conversion.pdf',metadata={'CreationDate':None})
