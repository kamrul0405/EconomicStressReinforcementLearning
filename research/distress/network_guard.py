"""Conditional sign-off vs slow committees. Uses the 1,024 saved configurations."""
from network_stress import *
from network_approval import solve
def evaluate(r,presolve=False):
    a=np.array([[stream(t,k,months=144,equal_life=True,delay=int(r.delay),carry=r.carry,
               ebitda=r.ebitda,conversion=r.conversion) for t in range(25)] for k in range(2)])
    curves=(a.cumsum(2),a@(1+r.rate)**(-np.arange(145)/12))
    out={'sample':int(r['sample'] if isinstance(r,pd.Series) else r.sample)}
    for key,month,common,trigger in [('rule',6,r.common,True)]:
        solve_case=lambda timeout:solve(4,r.line/4,month,1,1,int(r.delay),common,4,r.late,curves,timeout=timeout if presolve else 30,trigger=trigger,presolve=presolve,guard=True)
        try:q=solve_case(5)
        except ValueError:q=solve_case(30)
        if q is None:raise AssertionError(r.sample)
        (start,early,deferral,v,bound,peak),states=q
        out[key]=v;out[key+'_upper']=bound
        if not trigger:continue
        calm=states[0][-1];stress=states[2][-1]
        assert calm==states[1][-1] and stress==states[3][-1]==states[4][-1]
        out.update(calm=calm,stress=stress,launch=start,peak=peak)
        for count in [1,2]:
            wrong=stress if count==1 else calm
            plan=np.zeros(25)
            for part in wrong.split(';'):
                j,n=map(int,part.split(':'));plan[j]=n
            assert plan[0]==start and plan.sum()==100
            cash=start/4*((4-count)*curves[0][0,0]+count*curves[0][1,0])+plan[1:]@curves[0][:,1:].min(0)
            out[f'wrong{count}']=max(0.,-cash.min()-r.line)
    assert out['wrong1']<1e-5 and out['wrong2']<1e-5
    return out
def main(verify):
    z=classify(pd.read_csv(D/'uncertainty.csv'))
    v=z[z.funded]
    if verify:
        old=pd.read_csv(D/'guard.csv').set_index('sample')
        for i in [0,10,43,139,258,535,622,790]:
            r=v.iloc[i];a=evaluate(r);b=old.loc[r['sample']]
            assert a['rule']<=b.rule_upper+1e-5 and b.rule<=a['rule_upper']+1e-5
    else:
        rows=[];start=time.monotonic()
        for r in v.itertuples():
            rows.append(evaluate(r))
            if len(rows)%25==0:print(len(rows),round(time.monotonic()-start,1),flush=True)
        save(pd.DataFrame(rows),'guard',False)
    summarise(v,verify)
def summarise(v,verify):
    x=pd.read_csv(D/'guard.csv')
    d=v.merge(pd.read_csv(D/'trigger.csv'),on='sample').merge(x,on='sample',suffixes=('','_guard'),validate='one_to_one')
    assert len(d)==len(v)
    assert (d.rule_guard<d.rule_upper+.001).all()
    rows=[]
    for name,a in [('positive',d[d.positive]),('material',d[d.material]),('reversals',d[d.material&d.reversal3]),('recoveries',d[d.material&d.reversal3&(d.rule>d.local_upper+.001)])]:
        rows.append([name,len(a),(a.rule>a.local_upper+.001).sum(),(a.wrong2>.001).sum(),(a.rule_guard>a.local_upper+.001).sum(),
                     (a.rule_guard>a.third_upper+.001).sum(),(a.rule-a.rule_guard).median(),a.wrong2.max(),a.wrong2.median()])
    r=pd.DataFrame(rows,columns='set n restored vulnerable guarded better_than_slow cost max_gap median_gap'.split())
    save(r,'guard_summary',verify);print(r.round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
