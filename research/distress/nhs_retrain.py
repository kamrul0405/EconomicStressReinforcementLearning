import json,numpy as np
from pathlib import Path
import closure_mdp_gpu as m
import closure_ppo_gpu as p
o=m.O;t=json.loads((o/'nhs_calibration.json').read_text())
m.profiles=np.array([(a,b) for a in t['occ'] for b in t['occ']]);m.shock=np.array(t['shock'])
m.cash,m.serv,m.profitA,m.profitB,m.COST=m.tables()
m.O=o/'nhs_retrained';m.O.mkdir(exist_ok=True)
p.main()
