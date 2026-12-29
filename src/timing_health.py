"""Service-equivalent outcomes and observed activity/financial correlations."""
import argparse,csv,tempfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from . import timing as t,timing_capital as cap,timing_doubleq as dq
from .stress import write_csv
ROOT=t.ROOT;OUT=ROOT/"results/timing_health"
HEADROOM=np.array(t.SPEC["headroom"]);VOLUME=np.minimum(t.ASSETS[:,None,:],HEADROOM[None,:,:])
def exact(pol,rho):
    mass=np.zeros((t.A,3));mass[t.EMPTY]=1/3;served=np.zeros(2);potential=np.zeros(2)
    for q in range(t.H):
        flow=mass[:,:,None]*pol[q];new=np.zeros_like(mass)
        for i in range(t.A):
            for a in range(3):
                j=t.NEXT[i,a]
                if j>=0:new[j]+=flow[i,:,a]@t.P(rho)
        served+=np.einsum("ar,arj->j",new,VOLUME)
        potential+=np.einsum("ar,rj->j",new,HEADROOM);mass=new
    return served,potential

def simulate(pol,rho,r0,ur,ua):
    n=len(r0);r=r0.copy();a=np.zeros(n,int);npv=np.zeros(n);served=np.zeros((n,2));potential=np.zeros((n,2))
    P=np.cumsum(t.P(rho),axis=-1)
    for q in range(t.H):
        prob=pol[q,a,r];ac=np.sum(ua[:,q,None]>np.cumsum(prob,-1),axis=-1).clip(0,2)
        a=t.NEXT[a,ac];r=np.sum(ur[:,q,None]>P[r],axis=-1).clip(0,2)
        served+=VOLUME[a,r];potential+=HEADROOM[r]
        npv+=t.GAMMA**q*(-t.COST[ac]+t.GAMMA*t.CASH[a,r])
    return np.column_stack((npv,served,potential,100*served.sum(1)/potential.sum(1)))

def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return "", ""
    return np.corrcoef(x,y)[0,1],np.corrcoef(rankdata(x),rankdata(y))[0,1]

def activity():
    with (ROOT/"data/radnet_quarterly.csv").open() as fp:vol=list(csv.DictReader(fp))
    with (ROOT/"data/radnet_vintage_quarterly.csv").open() as fp:fin={r["quarter"]:r for r in csv.DictReader(fp)}
    q=[x["quarter"] for x in vol];z=np.array([[int(x[k]) for k in ("MRI","CT","Ultrasound","Mammography")] for x in vol])
    amount=z.sum(1);share=z[:,:2].sum(1)/amount
    revenue=np.array([float(fin[x]["group_revenue_usd_m"]) for x in q]);ebitda=np.array([float(fin[x]["group_adjusted_ebitda_usd_m"]) for x in q]);m=ebitda/revenue
    rows=[]
    for i in range(4,len(q)):
        rows.append([q[i],amount[i],100*(amount[i]/amount[i-4]-1),100*(revenue[i]/revenue[i-4]-1),100*(ebitda[i]/ebitda[i-4]-1),100*(share[i]-share[i-4]),100*(m[i]-m[i-4])])
    d=np.array([r[1:] for r in rows],float)
    pairs=[("selected procedure growth","group revenue growth",d[:,1],d[:,2]),("selected procedure growth","group adjusted EBITDA growth",d[:,1],d[:,3]),("MRI+CT selected-volume share change","group adjusted EBITDA margin change",d[:,4],d[:,5])]
    summary=[[a,b,len(x),*corr(x,y)] for a,b,x,y in pairs]
    return rows,summary
def write(dest):
    dest.mkdir(parents=True,exist_ok=True);fit,_=dq.fits("exploring");fixed,_=cap.fits()
    rng=np.random.default_rng(t.SPEC["evaluation_seed"]);n=t.SPEC["evaluation_paths"];r0=rng.integers(0,3,n);ur=rng.random((n,t.H));ua=rng.random((n,t.H))
    rows=[];contrasts=[];rngb=np.random.default_rng(197212)
    for i,rho in enumerate(t.RHOS):
        base=t.controls(rho)[0];_,_,mand=cap.mandatory_dp(rho)
        pols=[("early forced DP",[(0,base[1])]),("deadline committed DP",[(0,mand)]),("optional DP",[(0,base[0])]),("optional Double Q",[(s,t.deploy(z,t.K,i)) for s,z in zip(t.SEEDS,fit[t.K])]),("deadline Double Q",[(s,cap.policy(*z,i)) for s,z in zip(t.SEEDS,fixed)])]
        dic={}
        for name,items in pols:
            for seed,p in items:
                x=simulate(p,rho,r0,ur,ua);dic[name,seed]=x
                served,opp=exact(p,rho);pe,sp=corr(x[:,0],x[:,1:3].sum(1))
                rows.append([rho,name,seed,*served,served.sum(),opp.sum(),100*served.sum()/opp.sum(),x[:,-1].mean(),pe,sp,x[:,0].mean()])
        for a,b in [("deadline committed DP","early forced DP"),("optional DP","deadline committed DP")]:
            x=dic[a,0]-dic[b,0]
            boots=np.array([x[rngb.integers(0,n,n),-1].mean() for _ in range(3000)])
            contrasts.append([rho,a,b,np.mean(x[:,0]),np.mean(x[:,1:3].sum(1)),np.mean(x[:,-1]),*np.quantile(boots,[.025,.975]),*corr(x[:,0],x[:,1:3].sum(1))])
    write_csv(dest/"service_outcomes.csv",["rho","policy","seed","expected_mri_units","expected_ct_units","expected_service_units","expected_headroom_units","ratio_of_expected_service_pct","mean_path_fulfilment_pct","pearson_npv_service_units","spearman_npv_service_units","mc_npv"],rows)
    write_csv(dest/"service_contrasts.csv",["rho","policy","reference","delta_npv","delta_service_units","delta_path_fulfilment_pp","fulfilment_lo","fulfilment_hi","pearson_paired_deltas","spearman_paired_deltas"],contrasts)
    rows,summary=activity()
    write_csv(dest/"radnet_yoy.csv",["quarter","selected_procedures","selected_procedures_yoy_pct","revenue_yoy_pct","adj_ebitda_yoy_pct","mri_ct_share_change_pp","adj_ebitda_margin_change_pp"],rows)
    write_csv(dest/"radnet_correlation.csv",["x","y","n","pearson_r","spearman_r"],summary)
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    if a.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);write(d)
            for f in d.glob("*.csv"):check_table(f,OUT/f.name)
        print("Incremental service and observed correlation evidence verified")
    else:write(OUT)
if __name__=="__main__":main()
