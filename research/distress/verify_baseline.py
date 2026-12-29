"""Replay the exact 131072-step source benchmark from retained logs.
Run from repository root with the original replay requirements.
"""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
os.chdir(root);sys.path.insert(0,str(root/'scripts'))
import study,journal
study.benchmark()
journal.benchmark()
print('Source benchmark tables and figure regenerated from five logged runs.')
