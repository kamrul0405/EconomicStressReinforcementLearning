"""CPU tests for the absorbing action and difference-reward identities."""
from scarcity_env import *

def check():
    e=cohort(fit=True)
    assert max(pd.Period(k)+5 for k in e['meta'].origin)==pd.Period('2025-04')
    assert min(pd.Period(k) for k in TEST)==pd.Period('2025-05')
    rng=np.random.default_rng(391)
    for cap in CAP:
        raw=rng.integers(0,3,size=e['d'].shape)
        a=actions(raw)
        w=e['w'][:,None]
        covered=(a!=0)*np.minimum(1,e['d'])
        requests=(e['d']-covered)*w
        payment=((a==1)*.6+(a==2)*2.4)*w
        net=-cap*e['tot'][:,None]*np.ones((1,6))
        np.add.at(net,e['id'],requests)
        z=net[e['id']]
        reward=(w*covered-payment+np.maximum(z+w*covered,0)-np.maximum(z,0)).sum(1)
        old=cost(e,raw,cap)[0]
        for i in rng.choice(len(raw),80,replace=False):
            alt=raw.copy();alt[i,:]=0
            change=cost(e,alt,cap)[0]-old
            np.testing.assert_allclose(change.sum(),reward[i],atol=1e-8)
            assert np.abs(np.delete(change,e['id'][i])).max()<1e-8
        assert (actions(np.full_like(a,2))[:,1:]==3).all()
    print('240 marginal-reward checks, time split and absorbing purchase passed')
if __name__=='__main__':check()
