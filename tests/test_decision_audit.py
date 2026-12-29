import unittest
import numpy as np
from src.decision_audit import allocation, sample_shock_seed_means

class DecisionAudit(unittest.TestCase):
    def test_simple_allocation(self):
        cap=np.array([0.,0.]); demand=np.array([10.,10.]); price=np.array([1.,2.])
        for w in [0.,.25,1.]:
            a=allocation(cap,demand,price,3.,w,0.)
            f=np.exp(2*a); x=3*f/f.sum()
            self.assertAlmostEqual(x.sum(),3)
            self.assertLessEqual(x.max()/x.min(),np.exp(4)+1e-8)
            self.assertTrue(np.all(np.abs(a)<=1))
            access=x/price/demand
            score=access.mean()+w*access.min()
            grid=np.linspace(3/(1+np.exp(4)),3*np.exp(4)/(1+np.exp(4)),10001)
            trial=np.column_stack([grid,3-grid])/price/demand
            self.assertGreaterEqual(score+1e-8,(trial.mean(1)+w*trial.min(1)).max())
        a0=allocation(cap,demand,price,3.,0.,0.)
        a1=allocation(cap,demand,price,3.,1.,0.)
        def minimum(a):
            f=np.exp(2*a); x=3*f/f.sum()
            return np.min(x/price/demand)
        self.assertGreater(minimum(a1),minimum(a0))

    def test_lp_at_capacity(self):
        a=allocation([20,20],[10,10],[1,1],3,.25,.01)
        self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):
            allocation([1,2],[0,2],[1,2],3,.25,0)

    def test_bootstrap_pairing(self):
        x=np.full((5,7,3),4.)
        draws=sample_shock_seed_means(x,200,np.random.default_rng(42))
        np.testing.assert_array_equal(draws,np.full((200,3),4.))
        x[:,:,1]=-x[:,:,0]
        b=sample_shock_seed_means(x,20,np.random.default_rng(23))
        np.testing.assert_array_equal(b[:,1],-b[:,0])
