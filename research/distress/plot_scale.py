"""Paired changes in simulated NPV. One dot per paired training seed."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
D=Path("results/decision_filter")
df=pd.read_csv(D/'spend_pairs.csv')
d=pd.read_csv(D/'spend.csv')
names=['US','occupancy_only','shock_only','NHS']
labels=['US inputs','Occupancy only','Workload only','Both NHS inputs']
fig,ax=plt.subplots(figsize=(4.65,2.14))
fig.subplots_adjust(left=.306,right=.875,bottom=.26,top=.84)
ink='#152D49'
ax.set_xlim(-21,9);ax.set_ylim(-.55,3.55)
ax.axvline(0,c=ink,lw=.9,ls='--')
for j,tag in enumerate(names):
    x=1000*df.query("scale==@tag and grid=='new'").clean_minus_hidden.to_numpy()
    y=3-j
    col='#285EA0' if x.mean()>0 else '#B1432C'
    ax.hlines(y,x.min(),x.max(),colors=col,linewidth=1)
    ax.scatter(x,np.full(len(x),y),s=13,color=col,alpha=.68,edgecolors='white',linewidth=.35,zorder=3)
    ax.scatter([x.mean()],[y],s=31,color=ink,marker='D',edgecolors='white',linewidth=.55,zorder=4)
    ax.text(9.4,y,f'{x.mean():+.2f}',color=ink,weight='bold',fontsize=9.8,va='center')
ax.set_yticks(range(4),labels[::-1])
ax.set_xticks([-20,-15,-10,-5,0,5])
ax.tick_params(length=0,labelsize=9.5,colors=ink,pad=3)
ax.set_xlabel('Correct bin minus no report  (NPV × 1,000)',color=ink,fontsize=10,labelpad=3)
ax.text(-21,3.85,'Lower value',color='#B1432C',fontsize=9,weight='bold')
ax.text(8,3.85,'Higher',color='#285EA0',fontsize=9,weight='bold',ha='right')
ax.text(9.4,3.85,'Mean',color=ink,fontsize=9,weight='bold')
ax.spines[:].set_visible(False)
fig.savefig(D/'scale.pdf',metadata={'CreationDate':None,'ModDate':None})
# Comparison uses ratio of matched mean differences, not mean of ratios.
x=d.query("family=='PPO'").set_index(['grid','scale','rule']).drop(columns='family')
y=x.xs('clean',level='rule')-x.xs('hidden',level='rule')
y['outlay']=y.capex+y.temporary
y['recovery']=y.gross/y.outlay
np.testing.assert_allclose(y.gross-y.outlay,y.npv,atol=1e-11)
assert y.groupby(level='grid').outlay.std().max()<1e-11
for grid in ('legacy','new'):
    assert (df.query("grid==@grid and scale=='US'").clean_minus_hidden>0).all()
    assert (df.query("grid==@grid and scale=='NHS'").clean_minus_hidden<0).all()
    assert (df.query("grid==@grid and scale=='NHS'").clean_minus_local<0).all()
print(y.round(6).to_string())
