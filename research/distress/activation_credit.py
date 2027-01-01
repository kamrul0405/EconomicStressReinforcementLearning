"""Separate simple fee rebates from the change in actions. Same realisation in every leg."""
from activation_eval import *
from activation_rollout import O as BASE
def analyse(verify):
    W=dict(np.load(D/'ppo_3600.npz')); rows=[]
    for name in MODES:
        e=cohort(name)
        for lag in range(3):
            for cap in CAP:
                for i,s in enumerate(SEEDS):
                    r=[]
                    for flag in [0,1]:
                        features=np.broadcast_to([2*(cap-1),lag-1],(*e['d'].shape,2))
                        state=dict(e,x=np.concatenate([e['x'],features],axis=2))
                        net={k:W[k][12+i] for k in ['W','b','A','c']}
                        r.append(policy(state,1+(flag*2-1)/2,net))
                    pay=lambda a,c:ledger(e,a,lag,c,cap)[0].sum()
                    plain,same,change,creditless=pay(r[0],0),pay(r[0],1),pay(r[1],1),pay(r[1],0)
                    # Stated purchases in the late, no-credit corner have a simple replicating rental plan.
                    instant=np.full_like(r[0],2)
                    rent=np.zeros_like(instant);rent[:,lag:]=1
                    if lag==2:
                        np.testing.assert_allclose(pay(instant,0),pay(rent,0))
                        np.testing.assert_allclose(pay(instant,1),pay(rent,0)-.8*e['w'].sum())
                    rows.append([name,lag,cap,s,plain,same,change,creditless])
    d=pd.DataFrame(rows,columns='test lag cap seed no_credit same_actions changed_actions gross_changed'.split())
    v=d.groupby(['test','lag'])[['no_credit','same_actions','changed_actions','gross_changed']].sum().reset_index()
    v['rebate_only']=100*(1-v.same_actions/v.no_credit)
    v['response']=100*(v.same_actions-v.changed_actions)/v.no_credit
    v['total']=100*(1-v.changed_actions/v.no_credit)
    v['gross_premium']=100*(v.gross_changed/v.no_credit-1)
    v['credit_value']=100*(v.gross_changed-v.changed_actions)/v.no_credit
    np.testing.assert_allclose(v.total,v.rebate_only+v.response,atol=1e-8)
    np.testing.assert_allclose(v.total,v.credit_value-v.gross_premium,atol=1e-8)
    np.testing.assert_allclose(v[v.lag==0].rebate_only,0)
    print(v[['test','lag','rebate_only','response','total','gross_premium','credit_value']].round(3).to_string(index=False))
    save('bridge',v,verify);save('bridge_detail',d,verify)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    analyse(p.parse_args().verify)
