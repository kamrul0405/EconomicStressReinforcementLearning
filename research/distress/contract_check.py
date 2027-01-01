"""Reconcile policies and economics with independent one-contract ledgers."""
from contract_eval import *
def check():
    W=dict(np.load(D/'ppo_3600.npz'))
    cases=pd.read_csv(D/'by_case.csv')
    n=0
    for name in MODES:
        e=cohort(name)
        for cap in CAP:
            for ix,field,index in [(0,'both',None),(21,'wrong_rent',0),(42,'wrong_commit',1),(63,'wrong_emergency',2)]:
                quote=test[ix].copy()
                if index is not None: quote[index]*=-1
                true=price(test[[ix]])[0]
                accounts=[]
                for j in range(12,18):
                    actor={k:W[k][j] for k in ['W','b','A','c']}
                    env=dict(e)
                    env['x']=np.concatenate([e['x'],np.broadcast_to([2*(cap-1),*quote[:2]],(*e['x'].shape[:2],3))],axis=2)
                    raw=policy(env,1+quote[2]/2,actor)
                    bought=np.zeros(len(raw),bool)
                    total=0.
                    for t in range(6):
                        u=raw[:,t]
                        fee=np.where(bought,0,np.choose(u,[0,true[0],true[1]]))
                        bought|=u==2
                        spot=np.maximum(0,e['d'][:,t]-(bought|(u==1)))
                        aggregate=np.bincount(e['id'],weights=spot*e['w'])
                        total+=fee@e['w']+aggregate.sum()+true[3]*np.maximum(0,aggregate-cap*e['tot']).sum()
                    accounts.append(total)
                target=cases.query("test==@name and cap==@cap and scenario==@ix and policy==@field").cost.item()
                np.testing.assert_allclose(np.mean(accounts),target,rtol=1e-8)
                n+=1
    print(n,'case means independently reconciled')
if __name__=='__main__':check()
