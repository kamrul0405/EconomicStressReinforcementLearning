"""Three contrasts. Figure 12 generated entirely from saved replay outputs."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('results/scarcity/feed')
ink='#112c4a'; blue='#175d9b';rust='#ab4425';grey='#435670'
fig,(a,b,c)=plt.subplots(1,3,figsize=(11.25,3.38),gridspec_kw={'width_ratios':[.94,1.10,1]})
fig.subplots_adjust(left=.055,right=.974,bottom=.195,top=.738,wspace=.53)
for ax,title,sub in zip((a,b,c),['A   Value of information','B   Earlier reports','C   Rental exposure'],
                        ['Share of total NPV gain (%)','Change in commitments (%)','PPO saving vs fitted Q (%)']):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4,labelsize=10,colors=grey)
    ax.set_title(title,loc='left',fontsize=12.5,fontweight='bold',color=ink,pad=25)
    ax.text(0,1.065,sub,transform=ax.transAxes,fontsize=10.6,color=grey)
    ax.xaxis.label.set_color(grey)
v=pd.read_csv(D/'cross_attribution.csv').groupby('persistence')[['information','algorithm']].mean().loc[['0.0','0.5','0.9','all']]
p=100*v.information/v.sum(axis=1)
a.barh(range(4),p,color=blue,height=.59)
a.barh(range(4),100-p,left=p,color='#d6e2ec',height=.59)
for j,u in enumerate(p):a.text(3,j,f'{u:.1f}',va='center',color='white',fontsize=10.5,fontweight='bold')
a.set(yticks=range(4),yticklabels=['0','0.5','0.9','All'],ylim=(3.55,-.54),xlim=(0,100),xticks=[0,50,100],xlabel='Demand persistence (rows)')
b.axvline(0,color=grey,lw=.85)
z=pd.read_csv(D/'cross_control.csv')
for j,(s,k) in enumerate([(s,k) for s in ('MRI','CT') for k in ('ppo','fitted','rule')]):
    q=z[(z.service==s)&(z.method==k)&(z.variable=='buy')&(z['mode']=='matched')].iloc[0]
    y=5-j+.4*(j<3)
    color={'ppo':blue,'fitted':rust,'rule':grey}[k]
    b.plot([q.low,q.high],[y,y],lw=1.9,color=color)
    b.scatter(q.change,y,s=28,color=color,zorder=4)
    b.text(85,y,f'{q.change:+.1f}',va='center',fontsize=9.7,color=color)
b.axhline(2.7,c='#d4dfea',lw=.75)
b.set(yticks=[5.4,4.4,3.4,2,1,0],yticklabels=['MRI  PPO','Fitted Q','Rule','CT  PPO','Fitted Q','Rule'],xlim=(-45,119),ylim=(-.65,6.05),xticks=[-40,0,40,80],xlabel='Months 1-3 vs 3-5')
q=pd.read_csv(D/'cross_control.csv')
c.axhline(0,color=grey,lw=.8)
c.axvline(.6,color='#869cb1',lw=.9,ls='--')
for s,col,mark in [('MRI',blue,'o'),('CT',rust,'s')]:
    d=q[(q.service==s)&(q['mode']=='matched')].pivot(index='method',columns='variable',values='early')
    x=np.linspace(.45,.75,301)
    cash=lambda k:d.loc[k,'bill']+(x-.6)*d.loc[k,'rent']
    y=100*(1-cash('ppo')/cash('fitted'))
    c.plot(x,y,lw=2,color=col)
    c.scatter(x[::150],y[::150],s=28,color=col,marker=mark,zorder=3)
    c.text(.472,y[0]+(.12 if s=='MRI' else -.14),s,color=col,va='center',fontsize=10.5,fontweight='bold')
c.set(xticks=[.45,.6,.75],xticklabels=['0.45','0.60','0.75'],yticks=[-2,-1,0,1,2],ylim=(-2.3,2.35),xlim=(.432,.768),xlabel='Monthly rental price')
fig.savefig(D/'cross_policy.pdf',metadata={'CreationDate':None})

