import unittest
import numpy as np
from src import mpc, decision_audit

class TestMPC(unittest.TestCase):
    def test_one_step_equivalence(self):
        cap=np.array([20.,30.,35.,10.])
        d=np.array([40.,35.,40.,30.])
        p=np.array([.8,1.,1.4,1.1])
        for w in (0.,.25):
            s=mpc.allocation(cap,d[None],p[None],3,w,.002,.99)[0]
            a=decision_audit.allocation(cap,d,p,3,w,.002)
            x=np.exp(2*a); x=3*x/x.sum()
            def value(x):
                y=np.minimum(cap*.998+x/p,d)
                return y.sum()/d.sum()+w*(y/d).min()
            self.assertAlmostEqual(value(s),value(x),places=8)

    def test_horizon_feasibility_and_objective(self):
        c=np.array([1.,.2])
        d=np.array([[1.,1.],[1.,1.],[1.,1.]])
        p=np.array([[1.,.5],[.5,4.],[.5,4.]])
        s=mpc.allocation(c,d,p,.3,.25,.01,.99)
        np.testing.assert_allclose(s.sum(1),.3)
        self.assertTrue(np.all(s.max(1)/s.min(1)<=np.exp(4)*(1+1e-7)))
        def value(s):
            cap=c.copy(); score=0
            for t in range(3):
                cap=.99*cap+s[t]/p[t]
                y=np.minimum(cap,d[t])
                score+=.99**t*(y.mean()+.25*y.min())
            return score
        self.assertGreaterEqual(value(s)+1e-8,value(np.full((3,2),.15)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            mpc.allocation([1,1],[[1,1]],[[0,1]],3,.25,.01,.99)

if __name__=="__main__": unittest.main()

