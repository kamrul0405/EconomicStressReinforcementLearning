"""Offline consistency checks, no retraining, web access or integer solver required."""
import network_stress as st,network_trigger as tr,network_guard as gd
from network_budget import D,save,pd,np
from scipy.stats import qmc
z=st.classify(pd.read_csv(D/'uncertainty.csv'))
t=pd.read_csv(D/'trigger.csv');h=pd.read_csv(D/'guard.csv')
assert len(z)==1024 and not z.unresolved.any()
u=qmc.Sobol(d=8,scramble=True,seed=5011).random_base2(10)
for name,arr in zip('line delay late common rate ebitda conversion carry'.split(),[424+32*u[:,0],3+(10*u[:,1]).astype(int),.1+.25*u[:,2],u[:,3],.08+.08*u[:,4],1+2*u[:,5],.45+.30*u[:,6],.01+.03*u[:,7]]):
    np.testing.assert_allclose(z[name],arr,atol=1e-8)
f=z[z.funded]
assert len(f)==len(t)==len(h)
for key,_,_ in st.ARMS:
    assert (f[key+'_peak']<=f.line+.00001).all()
    assert (f[key+'_npv']<=f[key+'_upper']+.00001).all()
assert (f.central_upper+.001>=f.third_npv).all() and (f.third_upper+.001>=f.sixth_npv).all()
save(st.summary(z),'bands',True);save(tr.report(z,t),'trigger_report',True)
gd.summarise(f,True)
print('Verified base values and all design filters and counts.')
