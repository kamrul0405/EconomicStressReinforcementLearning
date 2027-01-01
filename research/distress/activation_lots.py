"""Integer programme: remove the arbitrary five-site batching restriction."""
from activation_rollout import *
from scipy.optimize import milp,Bounds,LinearConstraint
def schedule(limit,equal,lot,delay=6,ebitda=2,conversion=.60,rate=.12):
    end=144 if equal else 120
    paths=np.stack([[lot*stream(t,late,months=end,equal_life=equal,delay=delay,ebitda=ebitda,conversion=conversion) for t in range(25)] for late in [0,1]])
    # For any given date all open dates can realise either independent delay state.
    peak_coeff=-paths.cumsum(2).min(0).T
    pv=(.8*paths[0]+.2*paths[1])@((1+rate)**(-np.arange(end+1)/12))
    matrix=np.vstack([peak_coeff,np.full(25,lot)])
    lo=np.zeros(25);lo[0]=1
    result=milp(-pv,integrality=np.ones(25),bounds=Bounds(lo,25/lot),
        constraints=LinearConstraint(matrix,np.r_[np.full(end+1,-np.inf),25],np.r_[np.full(end+1,limit),25]),
        options={'mip_rel_gap':0})
    if result.status==2:return None
    assert result.success
    x=result.x.round().astype(int)
    assert x.sum()*lot==25 and (peak_coeff@x).max()<=limit+1e-6
    np.testing.assert_allclose(x@pv,-result.fun,atol=1e-6)
    return [','.join(f'{i}:{lot*n}' for i,n in enumerate(x) if n),float((peak_coeff@x).max()),float(x@pv)]
def main(verify):
    records=[];tab=pd.read_csv(O/'schedules.csv')
    for equal in [0,1]:
        for lot in (1,5):
            for limit in [106,107,108,109,110,111,112,113]:
                s=schedule(limit,equal,lot)
                if lot==5:
                    row=tab.query("aligned==@equal and scenario=='base' and limit==@limit").iloc[0]
                    np.testing.assert_allclose(row.expected_npv,s[-1],atol=1e-7)
                records.append([equal,lot,limit,*s])
    z=pd.DataFrame(records,columns='equal_life lot funding month_count peak npv'.split())
    print(z.query('equal_life==1').round(4).to_string(index=False))
    out=O/'lot_size.csv'
    if verify:
        # Distinct schedules can tie; validate the objective and feasible funding.
        pd.testing.assert_frame_equal(z.drop(columns=['month_count','peak']),pd.read_csv(out).drop(columns=['month_count','peak']),atol=1e-6,rtol=1e-8)
    else:z.to_csv(out,index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
