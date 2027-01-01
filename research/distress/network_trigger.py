"""Conditional sign-off vs slow committees. Uses the 1,024 saved configurations."""
from network_stress import *
from network_approval import solve
def evaluate(r,presolve=False):
    a=np.array([[stream(t,k,months=144,equal_life=True,delay=int(r.delay),carry=r.carry,
               ebitda=r.ebitda,conversion=r.conversion) for t in range(25)] for k in range(2)])
    curves=(a.cumsum(2),a@(1+r.rate)**(-np.arange(145)/12))
    out={'sample':int(r['sample'] if isinstance(r,pd.Series) else r.sample)}
    for key,month,common,trigger in [('rule',6,r.common,True),('ind_now',6,0,False),('ind_slow',9,0,False),
                                   ('joint_now',6,1,False),('joint_slow',9,1,False)]:
        solve_case=lambda timeout:solve(4,r.line/4,month,1,1,int(r.delay),common,4,r.late,curves,timeout=timeout if presolve else 30,trigger=trigger,presolve=presolve)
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
    if presolve and (out['ind_slow']>out['ind_now_upper']+1e-5 or out['joint_slow']>out['joint_now_upper']+1e-5):return evaluate(r,False)
    return out
def detail(g):
    a=g.rule>g.third_upper+.001
    b=g.rule_upper<g.third_npv-.001
    c=g.rule>g.local_upper+.001
    d=g.rule_upper<g.local_npv-.001
    x=(g.ind_slow>g.local_upper+.001)&(g.joint_slow_upper<g.local_npv-.001)
    gap=(g.central_npv-g.local_npv)
    return [len(g),a.sum(),b.sum(),c.sum(),d.sum(),(g.rule-g.third_npv).median(),(g.central_npv-g.rule).median(),
        (g.wrong2>.001).sum(),g.wrong2.max(),(g.ind_now-g.joint_now).median(),x.sum(),
        (g.ind_slow>g.local_upper+.001).sum(),(g.joint_slow>g.local_upper+.001).sum(),
        (g.rule-g.local_npv).median()]
def report(z,t):
    d=z[z.funded].merge(t,on='sample',validate='one_to_one')
    assert len(d)==z.funded.sum()
    assert (d.rule<=d.central_upper+.00001).all()
    subsets=[('feasible',d),('positive',d[d.positive]),('material',d[d.material]),('reversed',d[d.material&d.reversal3])]
    return pd.DataFrame([[label,*detail(g)] for label,g in subsets],columns='set n beat_delay lose_delay beat_local lose_local gain_delay lost_full false_clear max_shortfall dependence flip independent_win shared_win gain_local'.split())
def main(verify,full):
    z=classify(pd.read_csv(D/'uncertainty.csv'))
    v=z[z.funded]
    assert len(v)==864
    if verify:
        old=pd.read_csv(D/'trigger.csv').set_index('sample')
        for _,r in (v if full else v.iloc[[0,11,48,87,170,399,555,-1]]).iterrows():
            q=evaluate(r);y=old.loc[int(r['sample'])]
            for name in ['rule','ind_now','ind_slow','joint_now','joint_slow']:
                assert q[name]<=y[name+'_upper']+1e-5 and y[name]<=q[name+'_upper']+1e-5
    else:
        import tempfile,json
        path=Path(tempfile.gettempdir())/'network_5011_majority_clean.jsonl'
        rows=[json.loads(i) for i in path.read_text().splitlines()] if path.exists() else []
        start=time.monotonic()
        for r in v.iloc[len(rows):].itertuples():
            q=evaluate(r);rows.append(q)
            with path.open('a') as fh:fh.write(json.dumps(q)+'\n')
            if len(rows)%10==0:print(len(rows),round(time.monotonic()-start,2),flush=True)
        for j,q in enumerate(rows):
            if q['ind_slow']>q['ind_now_upper']+1e-5 or q['joint_slow']>q['joint_now_upper']+1e-5:rows[j]=evaluate(v.iloc[j],False)
        save(pd.DataFrame(rows),'trigger',False)
    t=pd.read_csv(D/'trigger.csv')
    result=report(z,t);save(result,'trigger_report',verify)
    print(result.round(4).to_string(index=False))
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--verify',action='store_true');pa.add_argument('--full',action='store_true')
    args=pa.parse_args();main(args.verify,args.full)