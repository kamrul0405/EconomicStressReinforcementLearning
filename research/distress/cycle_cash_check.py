"""Independent check: vector cash streams and forward bisection, not reverse recursion."""
import numpy as np
import pandas as pd
from itertools import product
from network_replan import basis
from pathlib import Path
P=Path("results/cycle")


def recompute(plan,k,rate):
    cum,pv=basis(1,6,4)
    flow=np.diff(cum,axis=-1,prepend=0)
    orders=dict(tuple(map(int,t.split(":"))) for t in plan.split(";"))
    assert orders.pop(0)==72 and sum(orders.values())==28
    first=18*((4-k)*flow[0,0]+k*flow[1,0])
    paths=np.stack([first+sum(count*flow[z,j] for (j,count),z in zip(orders.items(),flags))
                    for flags in product(range(2),repeat=len(orders))])
    lo,hi=0.,100.
    for _ in range(38):
        m=(lo+hi)/2
        equity=np.full(len(paths),174.4+m)
        trough=0
        for x in paths.T:
            equity=np.where(equity<0,equity*(1+rate)**(1/12),equity)+x
            trough=min(trough,equity.min())
        if trough< -261.6:lo=m
        else:hi=m
    expected=first+sum(count*(.8*flow[0,j]+.2*flow[1,j]) for j,count in orders.items())
    return hi,expected@(1.12**(-np.arange(145)/12))


if __name__=="__main__":
    d=pd.read_csv(P/"pacing.csv")
    t=pd.read_csv(P/"cross_schedule.csv").query("schedule_for==actual_late")
    for r in d.itertuples():
        old=t[(t.actual_late==r.late)&(t.rate==r.rate)].order_month_qty.item()
        need,pv=recompute(old,r.late,r.rate)
        new,value=recompute(r.schedule,r.late,r.rate)
        np.testing.assert_allclose([need,new,value,pv-value],[r.initial_need,r.new_need,r.new_pv,r.pv_cost],atol=1e-6,rtol=0)
        assert r.feasible and new<=r.limit+1e-6
    print("Reconstructed all 30 original and staged cases, including operating PV and debt limits.")
