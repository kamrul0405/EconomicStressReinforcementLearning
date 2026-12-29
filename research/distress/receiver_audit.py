import closure_mdp_gpu as m,pandas as pd,numpy as np
s=pd.read_csv('results/closure_mdp_sensitivity.csv')
xx=[]
for a,b,c in s[['deployable_spare_fraction','overtime_cost','expansion_cost']].drop_duplicates().itertuples(index=False,name=None):
 tab=m.tables(deploy=a,overcost=b,capcost=c)
 for k in range(m.K):
    v,q,p=m.bellman(k,tab=tab);vals=m.exact(k,p,tab=tab)
    xx.append([a,b,c,k,*vals,int(p[0,m.EMPTY,2]),q[0,m.EMPTY,2,2]-q[0,m.EMPTY,2,1]])
x=pd.DataFrame(xx,columns=['deployable_spare_fraction','overtime_cost','expansion_cost','context','npv','pv_service','npv_A','npv_B','pv_workload','initial_action','expand_B_advantage'])
x.to_csv('results/receiver_sensitivity.csv',index=False)
h=x[x.context==11];print('high-high/persistent 27 sensitivities B chosen',sum(h.initial_action==2),'A negative/B positive',sum((h.npv_A<0)&(h.npv_B>0)),'network positive A negative B positive',sum((h.npv>0)&(h.npv_A<0)&(h.npv_B>0)))
print(h[['npv','npv_A','npv_B','initial_action']].to_string(index=False))
