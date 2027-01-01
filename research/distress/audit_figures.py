"""Draw the paper's closure, mechanism and reporting comparisons directly from the estimates."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
import pandas as pd
import numpy as np
D=Path("results"); out=D/"audit_value"
navy,blue,rust,slate,grid,light='#132E4C','#17629B','#A34023','#465B6F','#D6DEE6','#ECF1F6'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.4,
 'text.color':navy,'xtick.color':slate,'ytick.color':slate,'axes.labelcolor':slate,'axes.edgecolor':grid,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def finish(fig,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def put(x,y,s,c=navy,size=8.5,b=False,align='left'):
    fig.text(x,y,s,color=c,fontsize=size,weight='bold' if b else 'normal',ha=align,va='center')
def panel(x,title):
    put(x,.93,title,size=10,b=True)
def divider(x):
    fig.add_artist(plt.Line2D([x,x],[.06,.97],color=grid,lw=.8,transform=fig.transFigure))
def hist(name,column):
    x=pd.read_csv(D/(name+'.csv'))
    return x[x[column]=='all'].set_index('metric')
m=hist('matched_summary','cohort');t=hist('sensitivity','subset')
z=pd.read_csv(D/'forecast_comparison.csv').query("test_year=='all'").set_index('model').mae_pp
fig=plt.figure(figsize=(6.75,2.40))
panel(.005,'A   Change near a closure');divider(.604)
panel(.626,'B   Forecast error')
put(.005,.795,'Outcome',slate);put(.584,.795,'Estimate',slate,align='right')
ax=fig.add_axes([.218,.185,.281,.535])
ax.set(xlim=(-11,16),ylim=(-.5,4.5),xticks=[-10,0,10],yticks=[])
ax.grid(axis='x',color=grid,lw=.6);ax.axvline(0,color=slate,lw=.9)
for j,(name,a) in enumerate([('Discharges',m.loc['vol_DID']),('  With trend',t.loc['trend_adjusted_volume']),
 ('Revenue',m.loc['revenue_DID']),('Margin',m.loc['margin_DID']),('  With trend',t.loc['trend_adjusted_margin'])]):
    y=.185+.535*(4.5-j)/5;adj=j in [1,4]; c=rust if adj else blue
    ax.plot([a.lo,a.hi],[4-j]*2,color=c,lw=1.6,solid_capstyle='round')
    ax.plot(a['mean'],4-j,'D' if adj else 'o',ms=5.5,mfc='white' if adj else c,mec=c,mew=1.3)
    put(.005,y,name,slate if adj else navy,b=not adj)
    put(.584,y,('%+.2f'%a['mean']).replace('-','−'),c,b=True,align='right')
put(.005,.036,'Log points for growth; percentage points for margin',slate,7.8)
put(.626,.795,'Mean absolute error (pp)',slate)
for x,s in [(.626,'Model'),(.843,'Own'),(.994,'+ Local')]:put(x,.64,s,navy,8.2,True,'left' if x<.8 else 'right')
for j,(label,key) in enumerate([('Ridge','ridge'),('Boosting','hgb')]):
    y=.50-j*.15
    put(.626,y,label)
    for x,k,c in [(.843,'own',navy),(.994,'network',rust)]:
        put(x,y,'%.3f'%z[key+'_'+k],c,9,True,'right')
put(.626,.195,'No change: %.3f pp'%z.zero_change,slate)
put(.626,.055,'Lower error is better',blue,b=True)
finish(fig,'evidence23')

a=pd.read_csv(out/'mechanism.csv').set_index('action')
fig=plt.figure(figsize=(6.75,2.35))
panel(.005,'A   Where the workload goes');divider(.552); panel(.575,'B   When the preferred site changes')
ax=fig.add_axes([.13,.175,.405,.575]);ax.set(xlim=(0,1),ylim=(-.5,2.5),xticks=[],yticks=[]);ax.axis('off')
left=np.zeros(3)
for key,label,c,x in [('regular','Regular',blue,.006),('emergency','Emergency',rust,.158),('unmet','Unserved','#CBD6E1',.365)]:
    w=(a[key]/a.demand).values
    ax.barh([2,1,0],w,left=left,height=.72,color=c,edgecolor='white',lw=.75)
    for j,value in enumerate(w):
        ax.text(left[j]+value/2,2-j,'%.0f'% (100*value),ha='center',va='center',color=navy if key=='unmet' else 'white',fontsize=8.4,weight='bold')
    left+=w
    fig.add_artist(Rectangle((x,.793),.018,.046,fc=c,transform=fig.transFigure))
    put(x+.025,.816,label,size=8.1)
np.testing.assert_allclose(left,1)
for j,s in enumerate(['Wait','Add A','Add B']): put(.005,.175+.575*(2.5-j)/3,s,b=True)
put(.005,.077,'Share of the same displaced workload (%)',slate)
ax=fig.add_axes([.658,.245,.318,.49])
q=a.loc[2].contribution-a.loc[1].contribution; y=a.loc[1].served-a.loc[2].served
cut=q/y
np.testing.assert_allclose(cut,.14,atol=1e-8)
ax.set(xlim=(0,.28),ylim=(-.014,.014),xticks=[0,.07,.14,.21,.28],yticks=[-.01,0,.01])
ax.set_yticklabels(['−.01','0','+.01'])
ax.axhline(0,color=slate,lw=.7);ax.axvline(cut,color=slate,lw=.8,ls=':')
ax.plot([0,.28],[q,q-.28*y],color=navy,lw=1.9)
ax.scatter([cut],[0],c=rust,zorder=4,s=25)
ax.axvspan(0,.14,color="#FCF2EB",zorder=-1);ax.axvspan(.14,.28,color="#EDF5FB",zorder=-1)
ax.text(.212,.0065,'A leads',ha='center',color=blue,weight='bold')
ax.text(.067,-.009,'B leads',ha='center',color=rust,weight='bold')
put(.575,.816,'B minus A: net contribution',slate)
put(.788,.051,'Penalty per unit left unserved',slate,8.2,align='center')
finish(fig,'mechanism23')

fig=plt.figure(figsize=(3.25,1.93))
z=pd.read_csv(out/'quality.csv').query("market=='US'").groupby(['site','accuracy']).value.mean()
b=pd.read_csv(out/'boundaries.csv').query("market=='US' and site=='B'").iloc[0]
def pct(x):return 100*(x-b.blind)/(b.full-b.blind)
ax=fig.add_axes([.12,.26,.819,.585])
ax.set(xlim=(50,100),ylim=(-2,82),xticks=[50,60,70,80,90,100],yticks=[0,25,50,75])
ax.grid(axis='y',lw=.5,color=grid)
for site,c in [('A',rust),('B',blue)]:
    a=z.loc[site]
    ax.plot(100*a.index,pct(a),color=c,lw=1.85,ls='-' if site=='B' else '--')
ax.axhline(pct(b.delayed),color=navy,ls=':',lw=1.3)
ax.scatter(100*b.accuracy_to_beat_delayed,pct(b.delayed),color=navy,s=19,zorder=4)
ax.text(51,58,'Both later',color=navy,weight='bold')
ax.text(82,67,'B now',color=blue,weight='bold')
ax.text(89,18,'A now',color=rust,weight='bold')
put(.008,.938,'Value of full information recovered (%)',size=8.6,b=True)
put(.54,.045,'Accuracy of the early report (%)',slate,8.4,align='center')
finish(fig,'timing23')
