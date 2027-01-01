"""Generate vector panels from archived estimates and independently reconstruct the service curve."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D=Path('results')
out=D/'distribution'
out.mkdir(exist_ok=True)
teal,navy,rust,muted='#087C78','#18334D','#BD5C3B','#7C9BAE'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#172D40','xtick.color':'#172D40','ytick.color':'#172D40',
                     'axes.titleweight':'bold','pdf.fonttype':42,'axes.linewidth':.75,'xtick.labelsize':8,'ytick.labelsize':8,
                     'axes.titlesize':10,'axes.titlepad':8,'axes.titlelocation':'left','legend.fontsize':7.5,'legend.frameon':False})
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def title(ax,label):
    ax.set_title(label,loc='left')

q=pd.read_csv(D/'calibration.csv').query("cohort=='development'")
occ=q.t_occ.quantile(.75)
high=np.expm1(q.groupby('event_id').vol_DID.mean().loc[lambda v:v>0].quantile(.9)/100)
ref=pd.read_csv(D/'audit_value/mechanism.csv')
base=.05*(1/occ-1)
def sweep(d,action):
    demand=np.outer(np.asarray(d),[.6,.4])
    free=base+.12*(np.arange(1,3)==action)
    own=np.minimum(demand,free)
    redirected=np.minimum((demand-own)[:,::-1],free-own)
    reg=own+redirected
    cover=np.clip(demand-own-redirected[:,::-1],0,.12)
    served=(reg+cover).sum(1)
    contribution=(.2*reg-.14*cover-.05*redirected).sum(1)
    assert np.all(served<=np.asarray(d)+1e-12)
    return served,contribution
loads=np.linspace(0,high,801)
fig,axes=plt.subplots(1,2,figsize=(7.15,2.64))
fig.subplots_adjust(left=.091,bottom=.207,right=.984,top=.845,wspace=.33)
rows=[]
for action,col,label,style,marker in [(0,muted,'Wait',':','^'),(1,teal,'Expand A','-','o'),(2,rust,'Expand B','--','s')]:
    values=sweep(loads,action)
    for ax,line,key in zip(axes,values,['served','contribution']):
        np.testing.assert_allclose(line[-1],ref.loc[action,key],atol=1e-10)
        ax.plot(loads,line,ls=style,color=col,label=label,lw=1.85)
        ax.plot(high,line[-1],marker,color=col,ms=4.5)
    rows.extend(zip([action]*len(loads),loads,*values))
pd.DataFrame(rows,columns=['action','load','served','contribution']).to_csv(out/'curve.csv',index=False,float_format='%.12g')
for ax in axes:
    ax.set_xlim(0,.51);ax.set_xticks(np.arange(6)*.1);ax.set_xlabel('Displaced workload (units)')
axes[0].set_ylim(0,.475)
axes[0].set_ylabel('Workload served (units)')
axes[0].legend(loc='upper left',handlelength=2.9,borderaxespad=.35)
axes[1].axhline(0,color='0.68',lw=.65,ls=':',zorder=-1)
axes[1].set_ylim(-.023,.045)
axes[1].set_ylabel('Operating contribution')
axes[1].set_yticks([-.02,0,.02,.04])
# At the high-demand crossing, expanding B begins to earn more than expanding A.
from scipy.optimize import brentq
def gap(d):
    return sweep([d],2)[1][0]-sweep([d],1)[1][0]
cut=brentq(gap,.30,.36)
print("Contribution crossing",cut)
assert .329 < cut < .330
assert gap(cut-.001)<0<gap(cut+.001)
axes[1].plot(cut,sweep([cut],1)[1][0],'o',ms=4,mfc='white',mec=navy)
axes[1].annotate('Equal return at %.3f'%cut,(cut,sweep([cut],1)[1][0]),(.278,.037),
    color=navy,fontsize=7.5,arrowprops=dict(arrowstyle='-',color=navy,lw=.7))
title(axes[0],'a   Access at each level of demand')
title(axes[1],'b   Return before expansion costs')
save(fig,'mechanism')
# Closure comparison and later forecast; no truncated bars.
fig,axes=plt.subplots(1,2,figsize=(7.15,2.55))
fig.subplots_adjust(left=.148,bottom=.213,right=.973,top=.84,wspace=.47)
m=pd.read_csv(D/'matched_summary.csv').query("cohort=='all'").set_index('metric')
t=pd.read_csv(D/'sensitivity.csv').query("subset=='all'").set_index('metric')
ax=axes[0]
for i,r in enumerate([m.loc['vol_DID'],t.loc['trend_adjusted_volume'],m.loc['revenue_DID'],m.loc['margin_DID'],t.loc['trend_adjusted_margin']]):
    c=teal if i in (0,2,3) else rust
    x=r['mean']
    ax.errorbar(x,i,xerr=[[x-r.lo],[r.hi-x]],color=c,lw=1.5,fmt='o' if c==teal else 's',ms=5,mfc=c if c==teal else 'white',capsize=3)
ax.set_yticks(range(5),['Discharges','With trend','Revenue','Margin','With trend'])
ax.axvline(0,color=muted,lw=.85,ls='--',zorder=-1)
ax.set(ylim=(4.5,-.5),xlim=(-10.5,16),xticks=range(-10,16,5),xlabel='Relative change (log points or pp)')
title(ax,'a   Outcomes near closures')
r=pd.read_csv(D/'forecast_comparison.csv').query("test_year=='all'").set_index('model').mae_pp
ax=axes[1]
for j,(k,c,marker,n) in enumerate([('ridge',rust,'s','Ridge'),('hgb',teal,'o','Boosting')]):
    v=[r[k+'_'+x] for x in ['own','network']]
    ax.plot([0,1],v,marker=marker,color=c,lw=1.8,ms=5,label=n)
    for i,y in enumerate(v):
        ax.text(i,y+.025,f'{y:.3f}',ha='center',va='bottom',fontsize=8,color=navy)
    ax.text(.50,np.mean(v)-.047,n,color=navy,fontsize=8,ha='center')
ax.axhline(r.zero_change,color=muted,lw=1,ls='--')
ax.text(.5,r.zero_change-.057,'No change: 8.733',color=navy,ha='center',fontsize=8)
ax.set(xlim=(-.25,1.25),xticks=[0,1],xticklabels=['Own','+ Local'],ylim=(8.10,8.77),ylabel='Forecast error (pp)')
title(ax,'b   Predicting margin change')
save(fig,'closure')
fig,ax=plt.subplots(figsize=(3.4,1.9))
fig.subplots_adjust(left=.143,bottom=.24,right=.935,top=.80)
q=pd.read_csv(D/'audit_value/quality.csv').query("market=='US'").groupby(['site','accuracy']).value.mean()
b=pd.read_csv(D/'audit_value/boundaries.csv').query("market=='US' and site=='B'").iloc[0]
pct=lambda v:100*(v-b.blind)/(b.full-b.blind)
for site,c,ls in [('A',rust,'--'),('B',teal,'-')]:
    y=q.loc[site]
    ax.plot(y.index*100,pct(y),ls=ls,color=c,lw=1.65)
ax.axhline(pct(b.delayed),color=navy,ls=':',lw=1.1)
ax.plot(100*b.accuracy_to_beat_delayed,pct(b.delayed),'o',ms=4,color=navy)
ax.text(51,57,'Both later',color=navy,fontsize=8)
ax.text(80,67,'B now',color=navy,fontsize=8)
ax.text(89,17,'A now',color=navy,fontsize=8)
ax.set(xlim=(50,100),ylim=(-2,81),yticks=[0,25,50,75],xlabel='Early report accuracy (%)')
title(ax,'Information gain recovered (%)')
save(fig,'accuracy')

