import unittest
import numpy as np
from src import gpu_search as g
from src.stress import simulate, shock_bank, BASE

class TestGPUActor(unittest.TestCase):
    def test_equal_and_permutation(self):
        obs=np.array([[20.,30.,40.,50.,55.,65.,75.,85.,1.,2.,3.,4.,0.]])
        np.testing.assert_array_equal(g.actor(np.zeros(5))(obs),np.zeros((1,4)))
        theta=np.array([2.,-1.,.3,.2,1.])
        perm=[2,0,3,1]
        x=obs[:,perm+[p+4 for p in perm]+[p+8 for p in perm]+[12]]
        np.testing.assert_allclose(g.actor(theta)(x),g.actor(theta)(obs)[:,perm])
        self.assertTrue((np.abs(g.actor(theta)(obs))<=1).all())

    def test_reproducibility(self):
        theta=[2.,-1.,.3,.2,1.]
        shock=shock_bank([111,112],BASE)
        x=simulate(BASE,shock,g.actor(theta))
        np.testing.assert_array_equal(x,simulate(BASE,shock,g.actor(theta)))
        with self.assertRaises(ValueError): g.actor([1,2])

if __name__=="__main__": unittest.main()

