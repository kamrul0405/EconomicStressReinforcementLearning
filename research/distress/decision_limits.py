"""Rebuild the two decision charts from the service and contract ledgers."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent / 'results'
navy, teal, rust, light = '#18334D','#087C78','#BD5C3B','#D5E0E8'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.labelcolor':navy,'xtick.color':navy,
 'ytick.color':navy,'text.color':navy,'pdf.fonttype':42,'axes.linewidth':.65,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False})

def canvas():
    fig,ax=plt.subplots(figsize=(3.7,1.87))
    ax.tick_params(axis='both',length=0,pad=4)
    ax.set_axisbelow(True)
    ax.spines['bottom'].set_color(light)
    return fig,ax

def save(fig,folder,key):
    fig.savefig(D/folder/(key+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(D/folder/(key+'.png'),dpi=240)
    plt.close(fig)

def reports():
    q=pd.read_csv(D/'access_floor/frontier.csv').query(
        "market=='US' and deploy==0.1 and extra==0.34 and build==0.08")
    v=q.pivot(index='floor',columns='arm',values='npv').loc[['none','pooled','context']]
    assert (v.B>v.A).all()
    start=(v.full-v.B).to_numpy()*1000
    end=(v.B-v.late).to_numpy()*1000
    assert np.all(start<end)
    fig,ax=canvas()
    fig.subplots_adjust(left=.237,bottom=.27,right=.975,top=.80)
    for i,(l,r) in enumerate(zip(start,end)):
        for a,b,c in [(0,l,navy),(l,r,teal),(r,2.3,light)]:
            ax.barh(i,b-a,left=a,height=.56,color=c)
    ax.axvline(1.5,ls='--',color=rust,lw=1.4)
    ax.set(xlim=(0,2.3),ylim=(2.5,-.52),xticks=np.arange(0,2.1,.5),
           yticks=[0,1,2],yticklabels=['None','Pooled','Each case'],xlabel='Fee per site (model units × 1,000)')
    ax.legend(handles=[mpl.patches.Patch(color=c,label=t) for c,t in
               [(navy,'Both'),(teal,'B only'),(light,'Neither')]],loc='lower center',
               bbox_to_anchor=(.44,1.01),ncol=3,handlelength=1.15,columnspacing=1.3)
    save(fig,'access_floor','report_menu')

def carry():
    data=pd.read_csv(D/'network_risk/sensitivity.csv').query(
        "service=='MRI' & period=='pooled' & baseline=='use' & credit==0.6 & method==comparator")
    fig,ax=canvas()
    fig.subplots_adjust(left=.16,right=.965,top=.80,bottom=.27)
    ax.axhline(0,color=navy,lw=.8)
    ax.grid(axis='y',color=light,linewidth=.5)
    for method,label,c,offset,m in [('ppo','PPO',rust,-.06,'o'),('fitted','Fitted Q',teal,.06,'s')]:
        q=data.query('method==@method').sort_values('months')
        assert q.months.tolist()==list(range(7)) and (q.n==34).all()
        ax.errorbar(q.months+offset,q.pct,yerr=[q.pct-q.low,q.high-q.pct],color=c,
                    fmt=m+'-',ms=3.4,lw=1.2,elinewidth=.72,capsize=1.9,label=label)
    ax.set(xlim=(-.4,6.4),ylim=(-10,20),xticks=range(7),yticks=[-10,0,10,20],
           ylabel='Gain (%)',xlabel='Months of extra use after expiry')
    ax.legend(loc='lower center',bbox_to_anchor=(.48,1.01),ncol=2)
    save(fig,'network_risk','residual')

if __name__=='__main__':
    reports()
    carry()

