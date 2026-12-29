"""Retrain only the inherited benchmark, never overwrite retained original logs."""
import json,subprocess,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];os.chdir(root)
cfg=json.loads((root/'configs/study.json').read_text());out=root/'research/distress/results/baseline_reruns';out.mkdir(parents=True,exist_ok=True)
for seed in cfg['seeds']:
    path=out/f'pendulum-{seed}.log'
    with path.open('w') as f:
        subprocess.run([sys.executable,'-u','vendor/ppo_continuous_action.py','--env-id',cfg['env'],'--seed',str(seed),'--no-cuda','--total-timesteps',str(cfg['benchmark_steps'])],stdout=f,check=True,env=dict(os.environ,OMP_NUM_THREADS='1'))
