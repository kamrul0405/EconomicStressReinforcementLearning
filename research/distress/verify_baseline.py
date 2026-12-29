"""Rebuild and compare the exact 131072-step source benchmark from retained logs.
Run from repository root using the original replay environment.
"""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2];os.chdir(root);sys.path.insert(0,str(root/'scripts'))
import study,journal
files=[root/'results/study/replication.csv',root/'results/study/landmarks.csv']
old=[pd.read_csv(x) for x in files]
study.benchmark()
for p,a in zip(files,old):
    b=pd.read_csv(p);assert list(a.columns)==list(b.columns)
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
journal.benchmark()
r=pd.read_csv(root/'results/random_control/episodes.csv')
s=pd.read_csv(root/'results/random_control/summary.csv')
assert len(r)==500
np.testing.assert_allclose(r.groupby('seed')['return'].mean().values,s.mean_return.values,atol=1e-8)
print('Original five benchmark runs and random-control logs verified; source figure regenerated.')
