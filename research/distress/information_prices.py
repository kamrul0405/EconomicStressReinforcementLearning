"""Figure: the incremental value of two reports. No hospital microdata required."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

D=Path(__file__).resolve().parent/'results'
OUT=D/'information_prices'
ink, blue, amber, teal,grey='#18334D','#647FA2','#BD5C3B','#087C78','#D1DAE1'
font='Times New Roman' if any(f.name=='Times New Roman' for f in fontManager.ttflist) else 'STIXGeneral'
mpl.rcParams.update({'font.family':font, 'font.size':9.0, 'axes.edgecolor':ink, 'axes.labelcolor':ink,
    'xtick.color':ink,'ytick.color':ink, 'text.color':ink, 'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'legend.frameon':False,'axes.linewidth':.6})

def prices():
    data=pd.read_csv(D/'staff_value/values.csv',dtype={'seed':str})
    data=data.query("sample=='test' and seed!='DP'").copy()
    keys=['seed','deploy','extra','build']
    q=data.query("accuracy in [0,0.8]").pivot(index=keys, columns='arm',values='increment')
    assert len(q)==360 and q.notna().all().all()
    np.testing.assert_allclose(q.neither,0,atol=1e-10)
    z=q[['occupancy','staff80','both80']].copy()
    z['combined_less_sum']=z.both80-z.staff80-z.occupancy
    v=data.query("arm=='both80'").pivot(index=keys,columns='accuracy',values='increment')
    assert v.index.equals(z.index)
    # Freeze all purchase decisions. The staffing signal is symmetric and binary;
    # the expectation is affine in the probability of receiving the correct label.
    np.testing.assert_allclose(v[.8],(v[.6]+v[1.])/2,atol=1e-10)
    np.testing.assert_allclose(z.both80,v[.8],atol=1e-11)
    z['at60']=v[.6]
    z['at100']=v[1.]
    m=z.groupby(level=0).mean()
    m.loc['mean']=m.mean()
    assert (m.at100>m.at60).all()
    for fee in (0,.0005,.001):
        m['break_even_'+str(int(fee*1e6))]=.6+.4*(fee-m.at60)/(m.at100-m.at60)
    bycase=z.groupby(level=keys[1:]).mean()
    assert len(bycase)==36
    ab=pd.read_csv(D/'staff_value/ablation.csv',dtype={'seed':str}).query("seed!='DP' and sample=='test'")
    ct=ab.groupby(['floor','arm']).size()
    assert len(ct)==12 and ct.eq(360).all()
    effects=ab.pivot_table(index='floor',columns='arm',values='increment').loc[['none','delayed','blind']]
    effects['sum_of_singles']=effects.staff80+effects.occupancy
    effects['interaction']=effects.both80-effects.sum_of_singles
    np.testing.assert_allclose(effects.loc['delayed','both80'],m.loc['mean','both80'],atol=1e-10)
    return m,bycase,effects

def draw(m,effects):
    fig,(a,b)=plt.subplots(1,2,figsize=(485/72,173/72))
    fig.subplots_adjust(left=.085,right=.979,bottom=.25,top=.875,wspace=.34)
    for ax,letter in zip((a,b),'ab'):
        ax.text(0,1.04,'('+letter+')',transform=ax.transAxes,weight='bold',va='bottom',fontsize=10)
        ax.set_ylim(-.63,3.02); ax.set_yticks([0,1,2,3])
        ax.axhline(0,color=ink,lw=.7)
        ax.tick_params(length=2,pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.4,color=grey)
    a.set_ylabel('Gross NPV gain (thousandths)')
    x=np.arange(3)
    for col,dx,c,label in [('sum_of_singles',-.165,blue,'Sum of separate gains'),('both80',.165,teal,'Joint gain')]:
        vals=1000*effects[col].to_numpy()
        a.bar(x+dx,vals,width=.30,color=c,label=label)
        for i,val in enumerate(vals):
            a.text(i+dx,val+(.08 if val>=0 else -.1),f'{val:.2f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=8.4)
    a.set_xlim(-.56,2.56);a.set_xticks(x,['None','Delayed PPO','Flexible buyer'])
    a.set_xlabel('Minimum service benchmark')
    a.legend(loc='upper center',bbox_to_anchor=(.52,1.015),ncol=2,handlelength=1.0,columnspacing=.8,handletextpad=.4,fontsize=8.2)
    p=np.linspace(.6,1,201)
    t=1000*(m.at60.to_numpy()[:,None]+(m.at100-m.at60).to_numpy()[:,None]*(p-.6)/.4)
    for y in t[:-1]:b.plot(100*p,y,color=blue,alpha=.62,lw=.7)
    b.plot(100*p,t[-1],color=teal,lw=2.0)
    x=100*m.loc['mean','break_even_0']
    b.scatter([x],[0],s=24,color=amber,zorder=5)
    b.annotate(f'{x:.1f}%',(x,0),xytext=(65,1.8),arrowprops={'arrowstyle':'-','color':ink,'lw':.7})
    b.set_xlim(59.5,100.5);b.set_xticks([60,70,80,90,100]);b.set_xlabel('Actual staffing check accuracy (%)')
    fig.savefig(OUT/'staffing.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/'staffing.png',dpi=245)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    m,cases,effects=prices()
    for df,name in [(m,'prices'),(cases,'scenarios'),(effects,'interaction')]:
        out=OUT/(name+'.csv')
        if args.verify:
            pd.testing.assert_frame_equal(df.reset_index().rename_axis(None,axis=1),pd.read_csv(out,dtype={'seed':str}),atol=1e-10,rtol=1e-9,check_dtype=False)
        else:df.to_csv(out,float_format='%.13g')
    print(m.loc['mean'])
    print('Positive across settings (out of 36)',(cases>1e-9).sum())
    if not args.verify:draw(m,effects)

