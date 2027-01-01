"""Cross-check two solver configurations. Retain the best feasible solution per
decision problem, not the one with the largest difference between policies."""
import network_trigger as tr, network_stress as st, network_guard as gd
from network_budget import D,pd,np,save
import argparse

def reconcile(verify,rebuilt):
    differences=[];issues=set();results={}
    for name,fields in [('uncertainty',['local_npv','central_npv','third_npv','sixth_npv']),
                        ('trigger',['rule','ind_now','ind_slow','joint_now','joint_slow']),('guard',['rule'])]:
        a=pd.read_csv(D/'audit'/(name+'_initial.csv')).set_index('sample')
        b=pd.read_csv(D/'direct'/(name+'.csv') if rebuilt else D/'audit'/(name+'_direct.csv')).set_index('sample')
        assert a.index.equals(b.index)
        result=b.copy()
        for col in fields:
            root=col.split('_npv')[0];upper=root+'_upper'
            assert (a[col].isna()==b[col].isna()).all()
            diff=(a[col]-b[col]).abs()
            for i in diff[diff>.001].index:
                issues.add(i);differences.append([i,name,col,a.loc[i,col],b.loc[i,col]])
            if name=='uncertainty':cols=[k for k in a if k.startswith(root+'_')]
            elif col=='rule':cols=['rule','rule_upper','calm','stress','launch','peak','wrong1','wrong2']
            else:cols=[col,upper]
            take=a[col]>b[col]+1e-7
            result.loc[take,cols]=a.loc[take,cols]
            result[upper]=np.maximum(a[upper],b[upper])
        results[name]=result.reset_index()
    z=st.classify(results['uncertainty']);t=results['trigger'];h=results['guard']
    assert len(z)==1024 and not z.unresolved.any()
    assert len(z[z.funded])==len(t)==len(h)
    d=t.merge(h,on='sample',validate='one_to_one',suffixes=('','_guard'))
    assert (d.rule_guard<=d.rule_upper+.001).all()
    assert (d.wrong1_guard<.00001).all() and (d.wrong2_guard<.00001).all()
    assert (z.third_npv-z.central_upper).max()<.001 and (z.sixth_npv-z.third_upper).max()<.001
    for name,g in results.items():save(g,name,verify)
    x=pd.DataFrame(differences,columns='sample table policy initial direct'.split())
    save(x,'solver_differences',verify)
    stabil=z[~z['sample'].isin(issues)]
    save(st.summary(stabil),'solver_sensitivity',verify)
    print(len(issues),'cases with one or more disagreements above $1k')
    save(st.summary(z),'bands',verify);save(tr.report(z,t),'trigger_report',verify)
    gd.summarise(z[z.funded],verify)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true');p.add_argument('--rebuilt',action='store_true')
    a=p.parse_args();reconcile(a.verify,a.rebuilt)