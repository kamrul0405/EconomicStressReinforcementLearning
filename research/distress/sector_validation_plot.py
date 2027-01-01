from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
O=Path('results/wider_healthcare')
a=pd.read_csv(O/'conversion_summary.csv')
b=pd.read_csv(O/'summary.csv')
fig,ax=plt.subplots(1,2,figsize=(10,4),gridspec_kw={'width_ratios':[1.05,1]})
x=a[(a.group=='sector')&(a.growth=='gt5')].set_index('level').loc[['provider_services_diagnostics','managed_care','devices','pharma']]
lab=['Providers / diagnostics','Managed care','Devices','Pharma']
for i,(_,r) in enumerate(x.iterrows()):
    ax[0].plot(r.loss1*100,i,marker='o',c='#B64A43')
    ax[0].hlines(i,r.lo*100,r.hi*100,color='#90A8BA')
    ax[0].text(102,i,f'{int(round(r.loss1*r.n))}/{int(r.n)}',va='center',fontsize=9)
ax[0].set(yticks=range(4),yticklabels=lab,xlim=(0,120),xticks=[0,25,50,75,100],xlabel='>1 pp margin loss given >5% revenue growth (%)')
ax[0].invert_yaxis()
ax[0].set_title('a  Observed conversion, FY22?25',loc='left',fontweight='bold',color='#142943')
m=b[b.group=='all'].set_index('method').loc[['unchanged','trailing3','half_shrinkage','baseline','extended']]
ax[1].barh(np.arange(5),m.mae,color=['#7892AC']*3+['#244A69','#B64A43'])
for i,val in enumerate(m.mae):ax[1].text(val+.09,i,f'{val:.2f}',va='center',fontsize=9)
ax[1].set(yticks=np.arange(5),yticklabels=['Unchanged','Trailing 3y','Half shrinkage','Ridge baseline','+ Financial headroom'],xlim=(0,4.35),xlabel='One-year-ahead absolute margin error (pp)')
ax[1].invert_yaxis();ax[1].set_title('b  Forecast errors, held-out years',loc='left',fontweight='bold',color='#142943')
for a in ax:
    a.spines[['top','right','left']].set_visible(False);a.tick_params(axis='y',length=0)
fig.tight_layout(w_pad=2)
fig.savefig(O/'sector_validation.pdf',metadata={'CreationDate':None})
