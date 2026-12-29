import unittest
import numpy as np
from src import timing as t,timing_explore as te,timing_shaping as ts,timing_doubleq as dq,timing_belief as tb,timing_capital as tc,timing_health as th
class TimingTests(unittest.TestCase):
    def test_stationary_regimes_and_budget(self):
        for r in t.RHOS:
            np.testing.assert_allclose(t.P(r).sum(1),1)
            np.testing.assert_allclose(np.ones(3)/3@t.P(r),1/3)
        for a in range(t.A):
            for ac in range(3):
                if t.MASK[a,ac]:
                    self.assertEqual(t.REMAIN[t.NEXT[a,ac]],t.REMAIN[a]-t.COST[ac])
        self.assertEqual(t.CASH[t.EMPTY].sum(),0)
    def test_bellman_and_wait(self):
        for rho in t.RHOS:
            p,v,q=t.controls(rho)
            np.testing.assert_allclose(t.backward(rho,policy=p[0])[0],v)
            self.assertGreaterEqual(v[0,t.EMPTY].mean(),t.backward(rho,policy=p[1])[0][0,t.EMPTY].mean())
            self.assertAlmostEqual(t.backward(rho,policy=p[5])[0][0,t.EMPTY].mean(),0)
            self.assertTrue(np.isfinite(q[0,t.EMPTY]).all())
        # Same instantaneous state but distinct duration: expected advantage changes sign.
        i=t.IDX[(0,1)]
        q0=t.backward(0)[1][1,i,0];q9=t.backward(.9)[1][1,i,0]
        self.assertLess(q0[0]-max(q0[1:]),0);self.assertGreater(q9[0]-max(q9[1:]),0)
    def test_ppo_gradient(self):
        rng=np.random.default_rng(10);n=t.H*t.K*t.A*3;log=rng.normal(0,.2,(n,3))
        p=t.probs(log,t.K);s=np.array([0,0,0,1,1,2]);a=np.array([0,1,2,2,1,0])
        old=np.log(p[s,a]);adv=np.array([-.3,.8,.2,-.6,.3,.9])
        obj,g,_=t.objective_gradient(log,t.K,s,a,old,adv,.2,.003)
        for i,j in [(0,0),(1,1),(2,2)]:
            x=log.copy();x[i,j]+=1e-6;y=log.copy();y[i,j]-=1e-6
            f=t.objective_gradient(x,t.K,s,a,old,adv,.2,.003)[0]
            b=t.objective_gradient(y,t.K,s,a,old,adv,.2,.003)[0]
            self.assertAlmostEqual(g[i,j],(f-b)/2e-6,places=7)
    def test_shaping_and_reset_budget(self):
        self.assertEqual(np.sum(t.H-te.starts()),t.SPEC["rollout_paths"]*t.H)
        ts.invariance()
    def test_doubleq_mask_and_terminal(self):
        n=t.H*t.K*t.A*3;q1=np.zeros((n,3));q2=q1.copy();rng=np.random.default_rng(23)
        pr=dq.behaviour(q1,q2,t.K,.1);self.assertTrue(np.all(pr[~dq.mask(t.K)]==0))
        s=np.array([0]*64);a=np.array([1]*64);r=np.full(64,2.);nxt=np.zeros(64,int);term=np.ones(64,bool)
        dq.batch_update(q1,q2,t.K,s,a,r,nxt,term,rng,.5)
        self.assertEqual(q1[0,1],1.);self.assertEqual(q2[0,1],1.)
    def test_bayesian_optimum(self):
        np.testing.assert_allclose(tb.posterior(0,0),1/3)
        self.assertGreater(tb.posterior(8,8)[-1],.7)
        v,_,p=tb.belief_backward()
        ev=tb.eval_value(p)
        np.testing.assert_allclose(ev@tb.PRIOR,v[0,0,t.EMPTY].mean(),atol=1e-12)
        known=np.mean([t.backward(r)[0][0,t.EMPTY].mean() for r in t.RHOS])
        self.assertLessEqual(ev@tb.PRIOR,known+1e-10)
    def test_fixed_capital_and_service(self):
        for rho in t.RHOS:
            _,_,p=tc.mandatory_dp(rho)
            comps=tc.exact_components(p,rho)
            self.assertAlmostEqual(comps[3],5)
            self.assertAlmostEqual(comps[4],0)
            self.assertAlmostEqual(comps[0],comps[1]-comps[2])
            served,opp=th.exact(p,rho)
            self.assertTrue(np.all(served<=opp))
            self.assertGreaterEqual(served.sum(),0)
            np.testing.assert_allclose(tc.budget_value(t.B,rho),t.backward(rho)[0][0,t.EMPTY])
    def test_actual_activity_scope(self):
        rows,s=th.activity();self.assertEqual(len(rows),7)
        self.assertTrue(all(-1<=x[3]<=1 for x in s))
if __name__=="__main__":unittest.main()
