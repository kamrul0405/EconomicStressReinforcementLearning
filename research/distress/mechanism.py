"""Exploratory, exact mechanism checks after the initial coursework experiments.
Controls are deterministic DP and frozen PPO evaluation, not additional clinical data.
"""
import numpy as np,pandas as pd,json
import closure_mdp_gpu as m
from pathlib import Path
O=Path('results')
def custom(share=.6,deploy=.1,emergency=.12,overcost=.34,capcost=.08,redirect=.05):
 """Generalised routing table. Exact agreement with original at defaults."""
 c=m.cost.copy();c[1:3]=capcost
 # dimensions profile, installed portfolio, action, next demand, receiver
 spare=np.minimum(.4,deploy*.5*(1/m.profiles-1))[:,None,None,None,:]
 cap=spare+.12*m.assets[m.safe][None,:,:,None,:]
 temp=np.zeros((m.U,2));temp[3,0]=.08;temp[4,1]=.08
 cap=cap+temp[None,None,:,None,:]
 flow=m.shock[None,None,None,:,None]*np.array([share,1-share])
 regular=np.minimum(flow,cap);rem=flow-regular;spare2=cap-regular
 moved=np.minimum(rem[...,::-1],spare2);regular=regular+moved;rem=rem-moved[...,::-1]
 overtime=np.minimum(rem,emergency);unit=.20*regular+(.20-overcost)*overtime-redirect*moved
 keep=m.MASK[None,:,:,None]
 ca=np.where(keep,unit[...,0],0);cb=np.where(keep,unit[...,1],0)
 ss=np.where(keep,(regular+overtime).sum(-1),0)
 expand=lambda x:np.repeat(x[:,:,None,:,:],m.R,axis=2)
 return expand(ca+cb),expand(ss),expand(ca),expand(cb),c
def fast(k,tab,weight=0):
 cs,ss,pa,pb,c=tab;profile,rho=divmod(k,3);trans=m.P[rho]
 v=np.zeros((m.H+1,m.A,m.R));pol=np.zeros((m.H,m.A,m.R),int);q=np.zeros((m.H,m.A,m.R,m.U))
 for t in range(m.H-1,-1,-1):
    future=v[t+1,m.safe][:,None,:,:]
    vals=-c[None,None,:]+m.gamma*np.einsum('arun,rn->aru',cs[profile]+weight*ss[profile]+future,trans)
    vals=np.where(m.MASK[:,None,:],vals,-np.inf)
    q[t]=vals;pol[t]=np.argmax(vals,axis=-1);v[t]=vals.max(-1)
 return v,q,pol
def oracle(masked,tab,rho):
 if not masked:raise ValueError("use full per context")
 # Since regime/portfolio transitions and initial distribution are independent
 # of capacity profile, and the policy never observes reward history,
 # uniform profile prior remains uniform for any reactive policy.
 avg=tuple(np.repeat(x.mean(axis=0,keepdims=True),m.C,axis=0) if i<4 else x for i,x in enumerate(tab))
 return fast(rho,avg)[2]
def audit():
 tab=custom()
 for a,b in zip(tab,m.tables()):np.testing.assert_allclose(a,b,atol=1e-12)
 for k in range(m.K):
    v,q,p=fast(k,tab);vv,qq,pp=m.bellman(k,tab=tab)
    np.testing.assert_allclose(v,vv,atol=1e-12);np.testing.assert_allclose(q,qq,atol=1e-12)
 # exact ceiling for memoryless partially observed policy
 rows=[]
 for market in ['US','NHS']:
    if market=='NHS':
     cfg=json.loads((O/'nhs_calibration.json').read_text())
     m.profiles=np.array([(a,b) for a in cfg['occ'] for b in cfg['occ']]);m.shock=np.array(cfg['shock'])
    tab=custom()
    for k in range(m.K):
      full=fast(k,tab)[2];partial=oracle(True,tab,k%3)
      for label,p in [('full-information DP',full),('masked reactive DP',partial)]:
        val=m.exact(k,p,tab=tab);rows.append([market,k,label,*val,int(p[0,m.EMPTY,2])])
 x=pd.DataFrame(rows,columns=['market','context','policy','npv','service','npv_A','npv_B','workload','initial_action'])
 x.to_csv(O/'information_oracle.csv',index=False)
 print('oracle information value',x.groupby(['market','policy']).npv.mean().to_string(),flush=True)
 return x
base_prof=m.profiles.copy();base_shock=m.shock.copy()
info=audit();m.profiles=base_prof;m.shock=base_shock
rows=[]
# Report action-switch boundary over a grid, not only the chosen 60/40 point.
for share in np.linspace(.5,.9,41):
 for over in np.linspace(.20,.55,36):
    tab=custom(share=share,overcost=over)
    v,q,p=fast(11,tab)
    values=q[0,m.EMPTY,2]
    val=m.exact(11,p,tab=tab)
    rows.append([share,over,int(p[0,m.EMPTY,2]),values[2]-values[1],val[0],val[2],val[3],val[1]/val[4]])
d=pd.DataFrame(rows,columns=['share_A','emergency_cost','initial_action','B_minus_A','npv','npv_A','npv_B','fulfilment'])
d.to_csv(O/'routing_surface.csv',index=False)
base=d[(np.isclose(d.share_A,.6))&(np.isclose(d.emergency_cost,.34))]
print('base routing',base.to_string(index=False),flush=True)
print(d.groupby('initial_action').size().to_string(),flush=True)
# Weighted objectives sample the supported financial/service frontier.
tab=custom();front=[]
for w in np.linspace(0,1,51):
 for k in range(m.K):
    p=fast(k,tab,w)[2];v=m.exact(k,p,tab=tab)
    front.append([w,k,*v])
f=pd.DataFrame(front,columns=['service_weight','context','npv','service','npv_A','npv_B','workload'])
f['fulfilment']=f.service/f.workload;f.to_csv(O/'service_frontier.csv',index=False)
s=f.groupby('service_weight')[['npv','fulfilment']].mean()
print('frontier best sample at >=95%',s[s.fulfilment>=.95].sort_values('npv',ascending=False).head(1).to_string(),flush=True)
print('all mechanism checks complete')
