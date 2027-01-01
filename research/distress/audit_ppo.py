"""Train single-site and delayed-information PPO; replay evaluates without GPU."""
import argparse
from audit_information import *
OUT=D/'audit_value'
seeds=[21,42,63,84,105]
arms=['A','B','late']
def mapping(arm):
    t,k,a,r=np.indices((6,12,6,3))
    profile=k//3
    code={'A':2*(profile//2),'B':profile%2,'late':np.where(t==0,0,profile)}[arm]
    return (((t*12+code*3+k%3)*6+a)*3+r).ravel()
def train():
    import closure_ppo_gpu as algo
    dev=algo.Device()
    print(dev.dev.name,algo.nactive*algo.UPDATES,flush=True)
    for seed in seeds:
        for arm in arms:
            target=OUT/f'{arm}_{seed}.npz'
            if target.exists():raise FileExistsError(target)
            z,v,p,h=algo.train(seed,False,dev,mapping(arm))
            np.savez_compressed(target,logits=z,critic=v,policy=p,history=np.array(h))
            print(seed,arm,h[-1],flush=True)
def test(verify):
    env=setup('US',.1,.34,.08)
    cash,served,ot,reg,fees,shock=env
    out=[];history=[]
    for arm in arms:
        for seed in seeds:
            z=np.load(OUT/f'{arm}_{seed}.npz')
            policy=z['policy']
            idx=mapping(arm)
            row=np.where(ok[(idx//3)%6],z['logits'][idx],-np.inf)
            np.testing.assert_array_equal(row.argmax(1),policy.ravel())
            assert np.array_equal(policy.ravel(),policy.ravel()[idx])
            assert z['history'][-1,1]==7854210
            for update,samples,v in z['history']:history.append([arm,seed,int(update),int(samples),v])
            scores=[]
            for k in range(12):
                c,j=divmod(k,3)
                table=np.zeros((6,3,3))
                for t in range(5,-1,-1):
                    u=policy[t,k]
                    a=np.arange(6)[:,None]
                    assert ok[a,u].all()
                    after=table[nextk[a,u]].copy()
                    after[:,:,:,0]+=cash[c,a,u]
                    after[:,:,:,1]+=served[c,a,u]
                    after[:,:,:,2]+=shock
                    table=g*np.einsum('rs,arsl->arl',P[j],after)
                    table[:,:,0]-=fees[u]
                scores.append(table[0,2,0])
                out.append([arm,seed,k,c,rhos[j],int(policy[0,k,0,2]),*table[0,2]])
            np.testing.assert_allclose(np.mean(scores),z['history'][-1,2],atol=1e-9)
    d=save('policy',out,'arm seed context profile rho first_action npv served demand',verify)
    save('training',history,'arm seed update transitions npv',verify)
    print(d.groupby(['arm','seed']).npv.mean().unstack().to_string())
    print(d.groupby(['arm','rho']).npv.mean().unstack().to_string())
    print(d.groupby('arm').npv.mean())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--train',action='store_true')
    args=p.parse_args()
    if args.train:train()
    test(args.verify)

