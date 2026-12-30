"""Value of adaptive capital allocation, compared with ex-ante fixed commitments.
All quantities are scenario-model units; not observed cash flows or company values."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import closure_mdp_gpu as m
O=Path('results')/'adaptive_value';O.mkdir(parents=True,exist_ok=True)
TAB=m.tables()
def constrained(k,allowed,force_wait=False):
    cs,ss,pa,pb,c=TAB;profile,rho=divmod(k,3)
    v=np.zeros((m.H+1,m.A,m.R));p=np.zeros((m.H,m.A,m.R),int)
    for t in range(m.H-1,-1,-1):
      permitted=[0] if force_wait and t==0 else allowed
      for a,r in itertools.product(range(m.A),range(m.R)):
       assert 0 in permitted
       choices=[u for u in permitted if m.MASK[a,u]]
       values=[-c[u]+m.gamma*np.dot(m.P[rho,r],cs[profile,a,r,u]+v[t+1,m.NEXT[a,u]]) for u in choices]
       ix=int(np.argmax(values));v[t,a,r]=values[ix];p[t,a,r]=choices[ix]
    return p
def fixed_sequences():
    # Every feasible sequence, chosen before future workload is observed.
    n=[]
    for s in itertools.product(range(m.U),repeat=m.H):
      a=m.EMPTY;aa=[]
      for u in s:
       if not m.MASK[a,u]:break
       aa.append(a);a=m.NEXT[a,u]
      else:n.append((s,aa))
    return np.array([s for s,a in n]),np.array([a for s,a in n])
SEQ,ASSET=fixed_sequences()
def fixed(k):
    cs,ss,pa,pb,c=TAB;profile,rho=divmod(k,3);d=np.eye(m.R)[2];values=np.zeros(len(SEQ))
    for t in range(m.H):
      a=ASSET[:,t];u=SEQ[:,t]
      # Reward table conditional on current and next regime.
      expected=np.einsum('r,rn,irn->i',d,m.P[rho],cs[profile,a,:,u,:])
      values+=m.gamma**(t+1)*expected-m.gamma**t*c[u]
      d=d@m.P[rho]
    idx=int(values.argmax());s=SEQ[idx]
    pol=np.zeros((m.H,m.A,m.R),int)
    for t,u in enumerate(s):pol[t,ASSET[idx,t],:]=u
    actual=m.exact(k,pol,tab=TAB)
    np.testing.assert_allclose(actual[0],values[idx],rtol=1e-10,atol=1e-12)
    return pol,s
def main():
    rows=[]
    for k in range(m.K):
      op=m.bellman(k,tab=TAB)[2];fix,s=fixed(k)
      policies={'adaptive':op,'fixed_precommit':fix,'permanent_only':constrained(k,[0,1,2]),'temporary_only':constrained(k,[0,3,4]),'first_year_wait':constrained(k,list(range(m.U)),True),'no_response':np.zeros_like(op)}
      for name,p in policies.items():
       v=m.exact(k,p,tab=TAB)
       rows.append(dict(context=k,profile=k//3,rho=m.RHOS[k%3],policy=name,npv=v[0],fulfilment=v[1]/v[4],npv_A=v[2],npv_B=v[3],first_action=m.actions[p[0,m.EMPTY,2]],fixed_sequence=';'.join(m.actions[u] for u in s) if name=='fixed_precommit' else ''))
    d=pd.DataFrame(rows);w=d.pivot(index=['context','profile','rho'],columns='policy',values='npv').reset_index()
    for c in ['fixed_precommit','permanent_only','temporary_only','first_year_wait','no_response']:
      assert (w.adaptive>=w[c]-1e-10).all()
      w['value_vs_'+c]=w.adaptive-w[c]
    d.to_csv(O/'context_policies.csv',index=False);w.to_csv(O/'value_of_flexibility.csv',index=False)
    ppo=pd.read_csv('results/closure_ppo_results.csv');ppo=ppo[ppo.policy=='PPO full'].merge(w[['context','adaptive','fixed_precommit']],on='context',validate='many_to_one');ppo['gain_vs_fixed']=ppo.npv-ppo.fixed_precommit;ppo.to_csv(O/'ppo_vs_fixed.csv',index=False)
    print(ppo.groupby('rho')[['npv','fixed_precommit','adaptive','gain_vs_fixed']].mean());print('feasible sequences',len(SEQ));print(d.groupby('policy')[['npv','fulfilment']].mean());print(w.groupby('rho').mean(numeric_only=True).to_string());print(w.tail(3).to_string(index=False))
if __name__=='__main__':main()
