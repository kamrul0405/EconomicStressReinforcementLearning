import unittest
import numpy as np
from src import gpu_ppo as g, gpu_search as cem

class TestGpuPPO(unittest.TestCase):
    def test_policy_feature_equivalence(self):
        obs=np.array([[20,30,40,50,40,50,60,70,1,2,3,4,.5]])
        p=np.array([2.,-.5,.3,.9,1.])
        np.testing.assert_allclose(np.tanh(g.features(obs)@p),cem.actor(p)(obs))
    def test_gradient(self):
        rng=np.random.default_rng(13)
        F=rng.normal(size=(70,4,5));z=rng.normal(size=(70,4))
        par=np.array([.05,.1,-.02,.03,.01,-.5])
        old,_=g.density_and_score(par,F,z)
        par=par+np.array([.04,-.01,.02,.03,.05,.01])
        adv=rng.normal(size=70)
        obj,grad,_,_=g.ppo_objective_gradient(par,F,z,old,adv,.2)
        numeric=[]
        for i in range(6):
            shift=np.zeros(6);shift[i]=1e-6
            a=g.ppo_objective_gradient(par+shift,F,z,old,adv,.2)[0]
            b=g.ppo_objective_gradient(par-shift,F,z,old,adv,.2)[0]
            numeric.append((a-b)/2e-6)
        np.testing.assert_allclose(grad,numeric,atol=1e-6,rtol=1e-5)
    def test_gae_and_terminal(self):
        r=np.array([[1.,2.,3.]])
        np.testing.assert_allclose(g.discounted(r,.5),[[2.75,3.5,3.]])
        value=np.array([[2.75,3.5,3.]])
        np.testing.assert_allclose(g.gae(r,value,.5,.95),0,atol=1e-12)
        obs=np.array([[20,30,40,50,40,50,60,70,1,2,3,4,1]])
        np.testing.assert_allclose(g.critic_features(obs),0)
    def test_forecast_no_future(self):
        obs=np.array([[20,30,40,50,40,50,60,70,1,2,3,4,.5]])
        self.assertEqual(g.features(obs).shape,(1,4,5))
        self.assertTrue(np.isfinite(g.critic_features(obs)).all())

if __name__=="__main__":unittest.main()

