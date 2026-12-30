"""Plot accounting decomposition and pre-trend sensitivity from event-level results."""
import pandas as pd, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('results/investment_indicators');F=Path('figures')
s=pd.read_csv(R/'accounting_summary.csv');s=s[s.cohort=='all'].set_index('metric')
q=pd.read_csv(R/'pretrend_sensitivity.csv');q=q[q.cohort=='all'].set_index('metric')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
navy='#15334C';teal='#087C78';rust='#B34F35';grey='#798B9B'
fig,ax=plt.subplots(figsize=(3.42,2.05),layout='constrained')
rows=[('Discharge growth',s.loc['volume'],teal),('Revenue growth',s.loc['revenue'],navy),('Revenue per discharge',s.loc['revenue_intensity'],rust),('Expense per discharge',s.loc['expense_intensity'],grey),('Pre-trend adj. revenue / discharge',q.loc['adjusted_intensity'],navy)]
for i,(name,r,c) in enumerate(rows):
    ax.errorbar(r['mean'],i,xerr=[[r['mean']-r.lo],[r.hi-r['mean']]],fmt='o' if i<4 else 's',mfc=c if i<4 else 'white',color=c,ms=5,capsize=3,lw=1.4)
ax.set_yticks(range(5),[x[0] for x in rows]);ax.invert_yaxis();ax.axvline(0,color=grey,ls='--',lw=.8)
ax.set_xlabel('Relative change (log-pp; event bootstrap 95% intervals)');ax.set_title('Volume does not translate proportionally into revenue',loc='left',fontsize=8,weight='bold')
for ext in ['pdf','png']:fig.savefig(F/f'investment_conversion.{ext}',bbox_inches='tight',dpi=280,pad_inches=.05)
plt.close(fig)
