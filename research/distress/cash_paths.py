"""Figure 7. Unsmoothed paths and timing of liquidity needs, frozen stress experiment."""
from pathlib import Path
import argparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent/'results'/'monte_carlo'
OUT=D.parent/'decision_risk'
navy,teal,rust,muted='#18334D','#087C78','#B54E32','#6F8EA4'
font='Times New Roman' if any(f.name=='Times New Roman' for f in fontManager.ttflist) else 'STIXGeneral'
mpl.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':9.4,'text.color':navy,
    'xtick.color':navy,'ytick.color':navy,'axes.labelcolor':navy,'axes.edgecolor':navy,
    'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65,'pdf.fonttype':42})
def build(verify):
    with np.load(D/'paths_raw.npz',allow_pickle=False) as src:
        yr=src['event_year']
        end=src['uncertainty_ppo_full_terminal_npv']
        req=src['uncertainty_ppo_full_funding_requirement']
        reserve=src['reserve'].item()
    ok=req<=reserve+1e-10
    x=pd.read_csv(D/'plot_paths.csv').query("policy=='Uncertainty PPO full'").pivot(index='draw',columns='event',values='npv')
    t=pd.read_csv(D/'path_quantiles.csv').query("policy=='Uncertainty PPO full'").sort_values('event')
    assert np.array_equal(x.index,np.arange(180)) and len(end)==120000
    np.testing.assert_allclose(x.iloc[:,-1],end[:180],atol=1e-10)
    np.testing.assert_array_equal(yr,t.year)
    np.testing.assert_allclose(np.quantile(end,[.05,.5,.95]),t[['p05','median','p95']].iloc[-1],atol=1e-10)
    rows=[]
    for name,subset in [('all',np.ones(end.size,bool)),('positive',end>0),('nonpositive',end<=0)]:
        rows.append([name,int(subset.sum()),int((subset&~ok).sum()),(subset&~ok).sum()/subset.sum()])
    z=pd.DataFrame(rows,columns=['terminal_value','paths','shortfalls','conditional_probability'])
    out=OUT/'liquidity.csv'
    if verify:pd.testing.assert_frame_equal(z,pd.read_csv(out),rtol=1e-10,atol=1e-10)
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        z.to_csv(out,index=False,float_format='%.14g')
    print(z.to_string(index=False))
    if verify:return
    fig,(a,b)=plt.subplots(1,2,figsize=(488/72,191/72),gridspec_kw={'width_ratios':[1.36,1]})
    fig.subplots_adjust(left=.095,right=.98,top=.87,bottom=.22,wspace=.35)
    for ax,label in [(a,'(a)'),(b,'(b)')]:
        ax.text(0,1.06,label,va='bottom',transform=ax.transAxes,weight='bold',fontsize=10)
        ax.axhline(0,color=navy,linewidth=.6,zorder=.5)
        ax.tick_params(length=2.5,pad=3)
        ax.set(ylim=(-.37,.49),yticks=[-.3,-.15,0,.15,.3,.45])
    colors=LinearSegmentedColormap.from_list('paths',[rust,'#CD8D50','#676FA5',muted,teal])
    for path in x.to_numpy():
        a.plot(yr,path,lw=.55,color=colors(np.clip((path[-1]+.19)/.54,0,1)),alpha=.38)
    for col in ['p05','p95']:a.plot(yr,t[col],ls=(0,(3,2)),lw=.85,color=navy)
    a.plot(yr,t['median'],lw=1.5,color=navy)
    a.set(xlim=(-.08,6.08),xticks=range(7),xlabel='Year',ylabel='Cumulative discounted value')
    b.axvspan(reserve,.4,color='#F9EAE2',alpha=.75,zorder=-4)
    b.axvline(reserve,color=rust,linestyle=(0,(3,2)),lw=.9)
    b.hexbin(req,end,gridsize=(44,38),extent=(-.01,.405,-.37,.49),mincnt=1,bins='log',
             cmap=LinearSegmentedColormap.from_list('mass',['#B7C9D3','#38788B',navy]),linewidths=0)
    b.set(xlim=(-.01,.41),xticks=[0,.1,.2,.3,.4],xlabel='Cash required',ylabel='Final net present value')
    b.text(.39,.415,'Reserve 0.10',ha='right',fontsize=9,color=navy)
    fig.savefig(OUT/'cash_paths.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/'cash_paths.png',dpi=220)
    plt.close(fig)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    build(parser.parse_args().verify)

