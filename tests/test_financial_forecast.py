import unittest,numpy as np
from src import financial_forecast as f
class FinancialForecastTest(unittest.TestCase):
    def test_vintage(self):
        q,d,c,x,_=f.load();n=q.index("2025Q1")
        self.assertLess(d[n-1],d[n]);a=f.forecast(x[:n],c[:n])[0]
        changed=x.copy();changed[n:]*=1000;np.testing.assert_array_equal(a,f.forecast(changed[:n],c[:n])[0])
        np.testing.assert_allclose(x[1:5,2:5].sum(0),[233.023,188.070,43.661])
    def test_cash_bridge(self):
        _,b=f.guidance();self.assertAlmostEqual(b[7][9],81.7)
        self.assertEqual(b[-1][2],"2026-11-09");self.assertIsNone(b[-1][9])
    def test_forecast_dimensions(self):
        a,s,l,v=f.score();self.assertEqual(len(v),7);self.assertEqual(len(l),21)
        self.assertTrue(all(r[1]<r[2] for r in a))
if __name__=="__main__":unittest.main()
