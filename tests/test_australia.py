import unittest
import numpy as np
from src import australia as a
class AustraliaTest(unittest.TestCase):
    def test_profile(self):
        cfg,ix,raw=a.profile()
        self.assertEqual(raw.shape,(11,5))
        self.assertEqual(ix.shape,(21,4))
        np.testing.assert_allclose(ix[0],1)
        self.assertAlmostEqual(sum(cfg["demand"]),400)
        self.assertTrue((np.array(cfg["capacity"])<cfg["demand"]).all())
    def test_stress(self):
        cfg,ix,_=a.profile()
        c,d,p,w,m=a.inputs(0,cfg,ix)
        c2,d2,p2,w2,m2=a.inputs(2,cfg,ix)
        np.testing.assert_array_equal(d,d2)
        np.testing.assert_allclose(p2,p*1.25)
        self.assertAlmostEqual(m2,m*.75)
        np.testing.assert_array_equal(w,w2)
if __name__=="__main__":unittest.main()
