"""Exact deterministic five-wave scheduling under worst-path funding limits."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from activation_rollout import *
def search(equal,**kw):
    end=144 if equal else 120
    dates=np.arange(25)
    curves=np.stack([[5*stream(start,late,months=end,equal_life=equal,**kw)
                       for start in dates] for late in (0,1)])
    # At any month, each wave can be independently early or late.
    # Max over funding paths and time commutes. Use the lower cumulative cash
    # for each wave at that month; validate with all 32 wave-level paths.
    worst=curves.cumsum(2).min(0)
    pv=curves@((1+kw.get('rate',.12))**(-np.arange(end+1)/12))
    plans=np.array([(0,*v) for v in itertools.combinations_with_replacement(range(25),4)])
    assert len(plans)==20475
    deficit=np.concatenate([(-worst[ix].sum(1)).max(1)
                            for ix in np.array_split(plans,50)])
    value=(.8*pv[0]+.2*pv[1])[plans].sum(1)
    out=[]
    for funds in [105,106,107,108,109,110,111,112,113,115,120]:
        ok=deficit<=funds+1e-9
        if not ok.any():continue
        best=int(np.argmax(np.where(ok,value,-np.inf)))
        plan=plans[best]
        # Check using every wave state for this fixed schedule.
        calc=model(plan,'wave',months=end,equal_life=equal,**kw)
        np.testing.assert_allclose([value[best],deficit[best]],[calc[0],calc[4]],atol=1e-7)
        out.append([funds,int(ok.sum()),':'.join(map(str,plan)),deficit[best],value[best],calc[1]])
    return out
def go(verify):
    rows=[]
    for tag,kw in [('base',{}),('low',{'ebitda':1}),('high',{'ebitda':3}),
                   ('slow',{'conversion':.4}),('expensive',{'rate':.16}),
                   ('long_delay',{'delay':12}),('zero_carry',{'carry':0})]:
        for equal in [False,True]:
            rows.extend([[tag,int(equal),*q] for q in search(equal,**kw)])
    frame=pd.DataFrame(rows,columns='scenario aligned limit feasible start_months worst_funding expected_npv downside_npv'.split())
    print(frame.query("scenario=='base'").round(3).to_string(index=False))
    out=O/'schedules.csv'
    if verify:pd.testing.assert_frame_equal(frame,pd.read_csv(out),atol=1e-8,rtol=1e-8)
    else:frame.to_csv(out,index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    go(p.parse_args().verify)
