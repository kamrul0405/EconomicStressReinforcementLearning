"""Exhibit: no back-filling and no equity curve selected on outcomes."""
from market_test import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
s=pd.read_csv(O/'calendar.csv')
r=pd.read_csv(O/'regimes.csv')
ink='#192F4D';blue='#1C5D91';red='#AB452A';grey='#4F6379'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey})
f,(a,b)=plt.subplots(1,2,figsize=(9.8,3.18),gridspec_kw={'width_ratios':[1.2,1]})
f.subplots_adjust(left=.067,right=.99,wspace=.21,top=.77,bottom=.18)
for ax,title in [(a,'A   A recovery, not a full reversal'),(b,'B   Three samples, one rate cycle')]:
    ax.set_title(title,loc='left',fontweight='bold',fontsize=11.7,pad=20)
    ax.tick_params(length=0,pad=4)
    ax.spines[:].set_visible(False)
a.text(0,1.06,'Growth of $100 after assumed costs',transform=a.transAxes,color=grey)
y=np.r_[100,100*(1+s.change).cumprod().to_numpy()]
a.set_xlim(0,53)
a.axvspan(34,50,color='#DFEAF7')
a.axhline(100,color=grey,linestyle=':',lw=1)
a.plot(range(51),y,c=blue,lw=2.2)
a.scatter(50,y[-1],c=blue,s=25)
a.text(49.6,y[-1]-10,f'${y[-1]:.2f}',color=ink,weight='bold',ha='right')
a.text(42,99,'Yield ≥3%',fontsize=9.8,color=ink,ha='center',va='top')
a.set(xticks=[0,12,24,36,50],xticklabels=['Mar 14','Mar 17','Mar 20','Mar 23','Sep 26'],yticks=[60,70,80,90,100],ylim=(55,103))
b.text(0,1.06,'Net annualised arithmetic mean (%)',transform=b.transAxes,color=grey)
b.axhline(0,color=grey,lw=.8)
for j,(scope,col,label) in enumerate([('low',red,'Below 3%'),('high',blue,'At least 3%')]):
    temp=r[r.split==scope]
    pos=np.arange(3)+(j-.5)*.36
    b.bar(pos,temp.net,width=.325,color=col,label=label)
    for x,v in zip(pos,temp.net):b.text(x,v+(.3 if v>0 else -.3),f'{v:+.1f}',ha='center',va='bottom' if v>0 else 'top',fontweight='bold',color=col)
b.set(xticks=range(3),xticklabels=['Original','Replication','Additional'],ylim=(-8.4,10.5),yticks=[])
b.legend(frameon=False,loc='upper left',fontsize=9.6,handlelength=1,borderpad=.2)
f.savefig(O/'market.pdf',metadata={'CreationDate':None})
print(y[-1],(y/np.maximum.accumulate(y)-1).min())
