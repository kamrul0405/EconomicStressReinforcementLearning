"""Exploratory frozen-policy price sensitivity. No re-optimisation."""
import numpy as np
import pandas as pd
import argparse
from scarcity_env import O
from scarcity_eval import record

def main(verify):
    d=pd.read_csv(O/'anneal/by_group.csv')
    rows=[]
    for name,g in d.groupby('test'):
        v=g.groupby(['rule','seed'])[['cost','emergency']].sum()
        A=v.loc['informed']
        for base in ['ordinary','masked','threshold','fitted_Q','buy']:
            B=v.loc[base]
            if len(B)==1: B=pd.DataFrame(np.repeat(B.to_numpy(),len(A),axis=0),index=A.index,columns=A.columns)
            dc,de=(B-A).mean()
            tie=2-dc/de if abs(de)>1e-7 else np.nan
            # Counterfactual price multiplier on emergency volumes for BOTH policies.
            for price in [1.,1.5,2.,2.5,3.,4.,5.]:
                a=A.cost+(price-2)*A.emergency
                b=B.cost+(price-2)*B.emergency
                assert min(a.min(),b.min())>=0
                rows.append([name,base,price,100*(1-a.mean()/b.mean()),int((a<b).sum()),
                    100*(1-A.emergency.mean()/B.emergency.mean()),int((A.emergency<B.emergency).sum()),tie])
    z=pd.DataFrame(rows,columns='test benchmark price saving_pct cost_wins emergency_reduction_pct emergency_wins tie'.split())
    print(z.query("benchmark=='ordinary' and price in (2,3)").round(4).to_string(index=False))
    record('insurance',z,verify)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
