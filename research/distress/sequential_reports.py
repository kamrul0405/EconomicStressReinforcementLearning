"""Sequential report purchase: matched fixed-package comparator."""
import argparse,itertools
import numpy as np
import pandas as pd
from staff_value import CAL,TEST,QUOTES,OLD,NEW,models,branches,values,select,probs,N,D
OUT=D/'sequential_reports'
FEES=[.00005,.00025,.00075]
# Both labels always enumerated in the evaluator (unbought labels are hidden).
LABELS=list(itertools.product([0,1],repeat=2))
ARMS=['neither','occupancy','staff','both']
def entries(cal):
    """Common branch matrices and expected conditional calibration payoffs."""
    blind,_=select(cal,False,None)
    mats={}
    for name,occ,rel in [('neither',False,None),('occupancy',True,None),
                         ('staff',False,.8),('both',True,.8)]:
        q,labs=select(cal,occ,rel,blind_choice=blind)
        mats[name]=np.array([q[labs.index((b if occ else -1,s if rel else -1))] for b,s in LABELS])
    mass=np.zeros((4,3))
    gross={a:np.zeros((4,3)) for a in ARMS}
    for (d,e),(cash,service,_) in zip(CAL,cal):
        _,p=probs(d,True,.8)
        for y in range(4):
            for j in range(3):
                use=np.arange(N)%3==j
                pr=p[y,use]/(len(CAL)*4)
                mass[y,j]+=pr.sum()
                for a,z in mats.items():
                    gross[a][y,j]+=pr@cash[z[y,j],use]
    np.testing.assert_allclose(mass.sum(axis=0),1,atol=1e-12,rtol=0.)
    assert (mass>0).all()
    return mats,mass,{k:v/mass for k,v in gross.items()}
def menu(cal,fb,fs):
    matrix,mass,gross=cal
    # Report purchase masks (4 labels x 3 persistence cases x two fees).
    base={
        'neither':np.array([0,0]),'occupancy':np.array([1,0]),
        'staff':np.array([0,1]),'both':np.array([1,1])}
    policies={a:(matrix[a],np.broadcast_to(base[a],(4,3,2)),gross[a],np.full(3,a,dtype=object)) for a in ARMS}
    for name,first,second,fee,col in [('start_B','occupancy','staff',fs,0),
                                       ('start_S','staff','occupancy',fb,1)]:
        buy=np.zeros((4,3),dtype=bool)
        for first_result in (0,1):
            group=np.array([l[col]==first_result for l in LABELS])
            weight=mass[group]
            inc=np.sum(weight*(gross['both'][group]-gross[first][group]),axis=0)/weight.sum(axis=0)
            buy[group]=inc>fee+1e-9
        q=np.where(buy,matrix['both'],matrix[first])
        m=np.where(buy[:,:,None],base['both'],base[first])
        value=np.where(buy,gross['both'],gross[first])
        policies[name]=(q,m,value,np.full(3,name,dtype=object))
    # Each rho known. Tie-break by report count and then input order.
    def best(options):
        fee=np.array([fb,fs])
        out=[]
        for j in range(3):
            v=[];n=[]
            for name in options:
                q,m,value,_=policies[name]
                net=value-m@fee
                v.append(mass[:,j]@net[:,j])
                n.append(mass[:,j]@m[:,j].sum(axis=-1))
            best_value=max(v)
            tied=[i for i,x in enumerate(v) if x>=best_value-1e-9]
            pick=min(tied,key=lambda i:n[i])
            out.append(options[pick])
        q=np.stack([policies[name][0][:,j] for j,name in enumerate(out)],axis=1)
        m=np.stack([policies[name][1][:,j] for j,name in enumerate(out)],axis=1)
        v=np.stack([policies[name][2][:,j] for j,name in enumerate(out)],axis=1)
        return q,m,v,np.array(out)
    policies['fixed']=best(ARMS)
    # Include the fixed choices for exact tie handling; adaptive dominates fixed.
    policies['adaptive']=best(['neither','start_B','start_S',*ARMS[1:]])
    f=policies['fixed'];a=policies['adaptive'];fee=np.array([fb,fs])
    gain=np.sum(mass*((a[2]-a[1]@fee)-(f[2]-f[1]@fee)),axis=0)
    assert gain.min()>=-2e-9
    # Nonanticipativity: if a label is not purchased, flip it and verify
    # the same acquisition and action. If first label is bought, flips in
    # unbought second label cannot alter the action or second-buy decision.
    for name,(q,m,value,start) in policies.items():
        for j in range(3):
            for y,l in enumerate(LABELS):
                for col in range(2):
                    if m[y,j,col]==0:
                        f=list(l);f[col]=1-f[col];alt=LABELS.index(tuple(f))
                        assert q[y,j]==q[alt,j]
                        np.testing.assert_array_equal(m[y,j],m[alt,j])
    return policies
def score(policy,v,d,actual,fb,fs,blind):
    # Exact evaluation of every potential both-label outcome; labels not
    # purchased are integrated out and cannot influence branch/acquisition.
    q,m,_,start=policy
    cash,service,load=v
    ctx=np.arange(N)
    _,p=probs(d,True,actual)
    branch=q[:,ctx%3]
    buys=m[:,ctx%3]
    work=service[branch,ctx]
    fees=buys@np.array([fb,fs])
    net=cash[branch,ctx]-fees
    gross=(p*cash[branch,ctx]).sum(axis=0)
    serv=(p*work).sum(axis=0)
    blind_work=service[blind[0][0,ctx%3],ctx]
    diff=(serv-blind_work)/load
    diff0=(serv-service[0])/load
    conditional=(work-blind_work[None,:])/load
    avg_buy=np.einsum('yc,yck->k',p,buys)/N
    return dict(npv=(p*net).sum()/N,gross=gross.mean(),fees=(p*fees).sum()/N,
                occupancy_buys=avg_buy[0],staff_buys=avg_buy[1],
                both_buys=np.sum(p*buys.prod(axis=-1))/N,
                service=serv.sum()/load.sum(),
                blind_losses=int((diff< -1e-8).sum()),fixed_delayed_losses=int((diff0< -1e-8).sum()),
                conditional_losses=int((conditional[p>0]< -1e-8).sum()),
                worst_blind_pp=100*diff.min())
def volatile(rule_file,reference):
    """Post-hoc replay identical acquisition/action rules under staffing churn."""
    from staffing_path import markets,score as path_values
    rows=[]
    fee=.00025
    paths=['permanent','half_retained','annual_reset','opposite_after_one']
    for path in paths:
      for b in QUOTES:
        env={k:markets(*k,b,path) for k in TEST}
        for seed in OLD+NEW+['DP']:
            flow=branches(seed,b)
            val={k:path_values(v,flow) for k,v in env.items()}
            choices={}
            for name in ['neither','fixed','adaptive']:
                q=rule_file[(rule_file.seed==str(seed))&(rule_file.build==b)&
                            (rule_file.fee_B==fee)&(rule_file.fee_S==fee)&(rule_file.rule==name)]
                q=q.set_index(['label_B','label_S','rho']).sort_index()
                assert len(q)==12
                choices[name]=(q.branch.to_numpy().reshape(4,3),
                               q[['buy_B','buy_S']].to_numpy().reshape(4,3,2),None,None)
            for name,rule in choices.items():
                for d,e in TEST:
                    met=score(rule,val[d,e],d,.8,fee,fee,choices['neither'])
                    rows.append(dict(path=path,seed=str(seed),rule=name,build=b,deploy=d,extra=e,**met))
    r=pd.DataFrame(rows)
    k=['seed','rule','build','deploy','extra']
    permanent=r[r.path=='permanent'].set_index(k).sort_index()
    ref=reference[(reference['sample']=='test')&(reference.accuracy==.8)&
                  (reference.fee_B==fee)&(reference.fee_S==fee)&reference.rule.isin(choices)].set_index(k).sort_index()
    assert permanent.index.equals(ref.index)
    np.testing.assert_allclose(permanent[['npv','gross','fees','service','blind_losses','conditional_losses']],
                               ref[['npv','gross','fees','service','blind_losses','conditional_losses']],atol=1e-9,rtol=0)
    k=['path','seed','build','deploy','extra']
    a=r[r.rule=='fixed'].set_index(k)
    b=r[r.rule=='neither'].set_index(k)
    r=r.join(a[['npv']].rename(columns={'npv':'fixed_npv'}),on=k)
    r=r.join(b[['npv']].rename(columns={'npv':'blind_npv'}),on=k)
    r['increment']=r.npv-r.fixed_npv
    r['increment_blind']=r.npv-r.blind_npv
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    data=models()
    rows=[];rules=[]
    for b in QUOTES:
      for seed in OLD+NEW+['DP']:
        flow=branches(seed,b)
        val={k:values(v,flow) for k,v in data[b].items()}
        info=entries([val[k] for k in CAL])
        for fb,fs in itertools.product(FEES,repeat=2):
          choices=menu(info,fb,fs)
          blind=choices['neither']
          for name,policy in choices.items():
            q,m,_,start=policy
            for y,(bl,sl) in enumerate(LABELS):
              for j in range(3):
                rules.append(dict(seed=str(seed),build=b,fee_B=fb,fee_S=fs,rule=name,
                  label_B=bl,label_S=sl,rho=j,first=start[j],branch=q[y,j],
                  buy_B=m[y,j,0],buy_S=m[y,j,1]))
            for part,keys in [('cal',CAL),('test',TEST)]:
              for d,e in keys:
                for actual in ([.8] if part=='cal' else [.6,.8,1.]):
                  met=score(policy,val[d,e],d,actual,fb,fs,blind)
                  if part=='cal':assert met['conditional_losses']==0
                  rows.append(dict(seed=str(seed),build=b,fee_B=fb,fee_S=fs,rule=name,
                       sample=part,deploy=d,extra=e,accuracy=actual,**met))
    df=pd.DataFrame(rows)
    keys=['seed','build','fee_B','fee_S','sample','deploy','extra','accuracy']
    fixed=df[df.rule=='fixed'].set_index(keys)
    blind=df[df.rule=='neither'].set_index(keys)
    df=df.join(fixed[['npv','fees']].rename(columns={'npv':'fixed_npv','fees':'fixed_fees'}),on=keys)
    df=df.join(blind[['npv']].rename(columns={'npv':'blind_npv'}),on=keys)
    df['increment']=df.npv-df.fixed_npv
    df['increment_blind']=df.npv-df.blind_npv
    df['fee_saved']=df.fixed_fees-df.fees
    assert df.query("rule=='adaptive' and sample=='cal'").groupby(
        ['seed','build','fee_B','fee_S']).increment.mean().min()>-2e-9
    rulefile=pd.DataFrame(rules)
    vol=volatile(rulefile,df)
    for name,x in [('values',df),('rules',rulefile),('volatility',vol)]:
        path=OUT/(name+'.csv')
        if a.verify:pd.testing.assert_frame_equal(x,pd.read_csv(path,dtype={'seed':str}),
            check_dtype=False,rtol=1e-8,atol=1e-9)
        else:x.to_csv(path,index=False,float_format='%.13g')
    z=df.query("fee_B==0.00025 and fee_S==0.00025 and accuracy==0.8").copy()
    z['algorithm']=np.where(z.seed=='DP','DP','PPO')
    print(z.groupby(['algorithm','sample','rule'])[['increment','increment_blind','fees',
       'occupancy_buys','staff_buys','blind_losses']].mean().to_string())
    print(vol.assign(algorithm=np.where(vol.seed=='DP','DP','PPO')).groupby(
        ['algorithm','path','rule'])[['increment','increment_blind','blind_losses']].mean().to_string())
    print('Verified' if a.verify else 'Wrote',len(df),'evaluations and',len(vol),'volatility evaluations')
if __name__=='__main__':main()

