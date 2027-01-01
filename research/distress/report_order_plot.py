"""Chart of paid report decisions: fixed, sequential and neither on identical paths."""
import argparse
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent / 'results'
OUT=D/'case_balance'
ORDER=['permanent','half_retained','annual_reset','opposite_after_one']
LABELS=['Stable','Half retained','Redrawn','Reversed']
def totals():
    x=pd.read_csv(D/'sequential_reports/volatility.csv',dtype={'seed':str})
    x=x[x.seed!='DP']
    idx=['path','build','extra','deploy','seed']
    data=x.pivot(index=idx,columns='rule',values='npv')
    assert data.shape==(4*360,3) and not data.isna().any().any()
    data=data[['adaptive','fixed']].sub(data.neither,axis=0)
    np.testing.assert_allclose(data.adaptive-data.fixed,
        x.query("rule=='adaptive'").set_index(idx).increment.reindex(data.index),atol=1e-10)
    data['option']=data.adaptive-data.fixed
    settings=data.groupby(level=idx[:-1]).mean()
    assert len(settings)==144
    means=settings.groupby(level=0).mean().loc[ORDER].rename_axis(None,axis=1)
    for col in ['adaptive','fixed','option']:
        means[col+'_wins']=(settings[col]>1e-9).groupby(level=0).sum()
    avg_cost=x.groupby(['path','rule']).fees.mean().unstack()
    means['fee_saved']=avg_cost.fixed-avg_cost.adaptive
    means['gross_change']=means.option-means.fee_saved
    return means.reset_index()

def plot(t):
    navy,teal,rust,grey='#18334D','#087C78','#B54E32','#A9B9C4'
    font='Times New Roman' if any(f.name=='Times New Roman' for f in fontManager.ttflist) else 'STIXGeneral'
    mpl.rcParams.update({'font.family':font,'font.size':9,'text.color':navy,'axes.labelcolor':navy,
        'ytick.color':navy,'xtick.color':navy,'axes.spines.left':False,'axes.spines.right':False,
        'axes.spines.top':False,'axes.edgecolor':navy,'pdf.fonttype':42,'axes.linewidth':.6})
    fig,ax=plt.subplots(figsize=(235/72,126/72))
    fig.subplots_adjust(left=.255,right=.965,top=.803,bottom=.27)
    y=np.arange(4)
    fixed=t.fixed*1000;adaptive=t.adaptive*1000
    ax.axvline(0,color=navy,lw=.8,ls=(0,(3,2)))
    ax.hlines(y,fixed,adaptive,color=grey,lw=1.4)
    ax.scatter(fixed,y,c=rust,marker='s',s=21,label='Fixed package',zorder=3)
    ax.scatter(adaptive,y,c=teal,marker='o',s=22,label='Sequential',zorder=3)
    ax.set(yticks=y,yticklabels=LABELS,ylim=(3.55,-.55),xticks=[-2.5,-2,-1.5,-1,-.5,0,.5],
        xlim=(-2.63,.55),xlabel='Net gain vs neither (thousandths)')
    ax.tick_params(axis='y',length=0,pad=3)
    ax.tick_params(axis='x',length=2,pad=2)
    ax.legend(loc='lower center',bbox_to_anchor=(.376,1.01),ncol=2,frameon=False,
              handletextpad=.3,columnspacing=1.1,handlelength=.8,borderpad=.2)
    fig.savefig(OUT/'order.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/'order.png',dpi=245)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    t=totals()
    path=OUT/'order.csv'
    if args.verify:
        pd.testing.assert_frame_equal(t,pd.read_csv(path),rtol=1e-9,atol=1e-10)
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        t.to_csv(path,index=False,float_format='%.13g')
        plot(t)
    print(t.to_string(index=False))

