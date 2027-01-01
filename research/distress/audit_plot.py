"""Draw the Bayesian report audit, not an empirical validation study."""
import argparse
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta
from matplotlib.font_manager import fontManager

D=Path(__file__).resolve().parent/'results'
OUT=D/'decision_risk'
navy,teal,rust,muted='#18334D','#087C78','#B54E32','#6F8EA4'
font='Times New Roman' if any(f.name=='Times New Roman' for f in fontManager.ttflist) else 'STIXGeneral'
mpl.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':9.2,'text.color':navy,
 'xtick.color':navy,'ytick.color':navy,'axes.labelcolor':navy,'axes.edgecolor':navy,
 'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65,'pdf.fonttype':42})

def audit(verify):
    records=pd.read_csv(D/'bayes_audit/comparison.csv').query(
      "algorithm=='PPO' and prior=='uniform' and mode=='posterior' and rule=='adaptive' and sample=='test' and fee_B==.00025 and fee_S==.00025 and n in [5,10,50]").sort_values('n')
    table=records[['n','k','posterior_q','vs_neither','vs_fixed']].copy()
    assert table.n.tolist()==[5,10,50]
    a,b=1+table.k,1+table.n-table.k
    table['lower']=beta.ppf(.025,a,b)
    table['upper']=beta.ppf(.975,a,b)
    np.testing.assert_allclose(a/(a+b),table.posterior_q,atol=1e-10)
    obs=pd.read_csv(D/'bayes_audit/direction.csv').query(
        "algorithm=='PPO' and sample=='test' and mode=='separate' and rule=='adaptive'").sort_values('correct_low')
    assert obs.correct_low.tolist()==[3,4,5]
    np.testing.assert_allclose(obs.correct_low+obs.correct_high,8)
    np.testing.assert_allclose(obs.balanced_accuracy,.75)
    cols=['first_neither','first_start_B','first_start_S']
    arr=obs[cols].to_numpy()*90
    np.testing.assert_allclose(arr,np.rint(arr),atol=1e-8)
    np.testing.assert_allclose(arr.sum(1),90)
    print(table.to_string(index=False));print(np.rint(arr))
    if verify:
        pd.testing.assert_frame_equal(table.reset_index(drop=True),pd.read_csv(OUT/'posterior.csv'),atol=1e-10,rtol=1e-9)
        return
    OUT.mkdir(exist_ok=True,parents=True)
    table.to_csv(OUT/'posterior.csv',index=False,float_format='%.13g')
    f=plt.figure(figsize=(488/72,163/72))
    l=f.add_axes([.081,.235,.352,.64])
    r=f.add_axes([.612,.235,.365,.64])
    for ax,label in [(l,'(a)'),(r,'(b)')]:
        ax.text(0,1.05,label,transform=ax.transAxes,va='bottom',weight='bold',fontsize=10)
        ax.tick_params(length=2,pad=3)
    x=np.linspace(0,1,501)
    for row,col,ls in zip(table.itertuples(),[muted,rust,teal],['--','-.','-']):
        l.plot(x,beta.pdf(x,1+row.k,1+row.n-row.k),color=col,lw=1.55,ls=ls,label=f'{row.k} of {row.n}')
    l.set(xlim=(0,1),ylim=(0,8),xticks=[0,.2,.4,.6,.8,1],yticks=[0,2,4,6,8],
          xlabel='Chance of a correct label',ylabel='Posterior density')
    l.legend(loc='upper left',handlelength=1.6,fontsize=8.6,frameon=False,handletextpad=.5)
    y=np.arange(3)
    left=np.zeros(3)
    for v,col,nm in zip(arr.T,['#D7E2EB',navy,teal],['Skip','Occupancy','Staffing']):
        r.barh(y,v,left=left,height=.57,color=col,label=nm)
        for yy,xx,w in zip(y,left,v):
            if w>0:r.text(xx+w*.5,yy,str(round(w)),color=navy if nm=='Skip' else 'white',va='center',ha='center',fontsize=9)
        left+=v
    r.set(xlim=(0,90),ylim=(2.48,-.96),yticks=y,yticklabels=['2 false highs','1 of each','2 false lows'],
          xticks=[0,30,60,90],xlabel='Initial choices (90 cases)')
    r.legend(loc='upper center',ncol=3,borderaxespad=0,handlelength=.8,handletextpad=.35,columnspacing=.9,fontsize=8.3,frameon=False)
    f.savefig(OUT/'checks.pdf',metadata={'CreationDate':None,'ModDate':None})
    f.savefig(OUT/'checks.png',dpi=220)
    plt.close(f)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    audit(p.parse_args().verify)

