"""Paired sensitivity at 50% accuracy; plot original and replication seeds separately."""
from severity_train import OUT, SEED
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import t
d=pd.read_csv(OUT/'detail.csv')
d=d[d.policy=='aware'].copy()
d['delta']=1000*((d.correct+d.incorrect)/2-d.hidden)
x=d.groupby(['seed','error']).delta.mean().unstack()
x=x[['adjacent','uniform']]
diff=x.drop('DP').eval('uniform - adjacent')
print("Paired shift x1000",diff.mean(),t.interval(.95,len(diff)-1,loc=diff.mean(),scale=diff.sem()))
fig,ax=plt.subplots(figsize=(3.9,2.36))
fig.subplots_adjust(left=.15,right=.965,bottom=.16,top=.82)
ax.axhline(0,c='#152942',lw=.85,ls=':')
for s,row in x.iterrows():
    col,lw,lab,style=('#B74A36',1.9,'New seed','s-') if s==str(SEED) else (('#1A314C',1.6,'Exact DP','^--') if s=='DP' else ('#6694B8',1.2,'Original seeds','o-'))
    ax.plot([0,1],row.values,style,c=col,lw=lw,ms=4,label=lab)
ax.set(xticks=[0,1],xticklabels=['Adjacent errors','Uniform errors'],xlim=(-.17,1.17),ylim=(-2,2.4))
ax.set_ylabel('NPV gain × 1,000',fontsize=10)
ax.tick_params(length=0,labelsize=9,pad=4)
ax.spines[:].set_visible(False)
h,l=ax.get_legend_handles_labels()
keys=['Original seeds','New seed','Exact DP']
fig.legend([h[l.index(k)] for k in keys],keys,loc='upper center',frameon=False,fontsize=8.5,ncol=3,columnspacing=.8,handlelength=1.4,handletextpad=.4)
fig.savefig(OUT/'paired.pdf',metadata={'CreationDate':None})
# Five original seeds only: keep the new-seed check separate.
original=x.drop(['DP',str(SEED)]).copy()
original['uniform_minus_adjacent']=original.uniform-original.adjacent
for k,v in original.items():
    print(k,'x1000: mean, positive seeds, paired t interval',v.mean(),int((v>0).sum()),t.interval(.95,len(v)-1,loc=v.mean(),scale=v.sem()))
