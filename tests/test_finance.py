import unittest
import numpy as np
from src import finance as f

class TestFinance(unittest.TestCase):
    def test_profile(self):
        cfg,w,factors,c=f.profile()
        np.testing.assert_allclose(np.sum(cfg["demand"]),400)
        np.testing.assert_allclose(w@np.array(cfg["demand"])/400,1)
        np.testing.assert_allclose(factors[:4].mean(0),1)
        self.assertEqual(c.shape,(11,4))
    def test_dcf_timing(self):
        y=np.array([[[2.,3.,4.,5.],[2.,3.,4.,5.]]])
        b=np.ones_like(y);w=np.ones(4)
        pv,cost=f.cash_components(y,b,w,.5)
        np.testing.assert_allclose(pv,[7.5]);np.testing.assert_allclose(cost,[4.5])
    def test_effective_price_preserves_source(self):
        obs=np.ones((2,13));x=f.effective(obs,np.array([2.,1.,.5,1.]))
        np.testing.assert_allclose(x[0,8:12],[.5,1.,2.,1.])
        np.testing.assert_allclose(obs,1)
    def test_planner_feasible(self):
        cfg,w,_,_=f.profile();obs=np.r_[cfg["capacity"],cfg["demand"],cfg["unit_price"],0.][None]
        a=f.plan(cfg,w,.12)(obs)
        self.assertEqual(a.shape,(1,4));self.assertTrue((np.abs(a)<=1).all())

if __name__=="__main__":unittest.main()

