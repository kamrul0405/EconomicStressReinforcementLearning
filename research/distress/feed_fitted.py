"""Independent, low-dimensional fitted-Q timing control.
Estimate the option to defer using train-fold episodes only. Reprice
candidate shadow costs against the full group cash ledger before selection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from feed_eval import *
def basis(e,i,h,wide):
    # Same decision-time measurements, without the month (backward recursion).
    x=e['x'][i,:,h,1:]
    u,v,w,z=x.T
    features=[np.ones(len(x)),u,v,w,z,u*v,u*w,u*z,v*w,v*z,w*z,u*u,v*v,w*w,z*z]
    if wide:
        # Queue is only observed at t-1. Not used in either delayed arm.
        features.extend(e['x'][2,:,h,1:4].T)
    return np.column_stack(features)
def backward(a,b,i,lead,wide):
    loads=a['d'].clip(max=1)
    prices=np.arange(10,21)[None]/10
    alive=np.zeros((len(loads),len(prices[0])))
    out=[np.zeros((11,len(x['w']),6),dtype=int) for x in [a,b]]
    for h in range(5,-1,-1):
        x=basis(a,i,h,wide);z=basis(b,i,h,wide)
        y=np.hstack((loads[:,h,None],loads[:,h+lead:].sum(axis=1,keepdims=True),alive))
        coef=np.linalg.solve(x.T@x+2*np.eye(x.shape[1]),x.T@y)
        for j,X in enumerate([x,z]):
            pred=X@coef
            rent=pred[:,0:1].clip(0,1)*prices-.6
            buy=pred[:,1:2].clip(0,max(0,6-h-lead))*prices-2.4
            future=pred[:,2:].clip(min=0)
            values=np.stack([future,future+rent,buy],axis=-1)
            out[j][:,:,h]=values.argmax(2).T
            if not j:alive=values.max(2)
    return out
def main(verify):
    rows=[];ranks=[]
    for name,lead,i in product(['MRI','CT'],[1,0],range(8)):
        a=panel(name,i,True);b=panel(name,i,False)
        ix=b['meta'].drop_duplicates(['origin','parent'])
        for tag,arm,wide in [('fresh',0,False),('stale',1,False),('combined',0,True)]:
            ta,tb=backward(a,b,arm,lead,wide)
            for cap in CAP:
                k=np.argmin([ledger(a,v,lead,0,cap)[0].sum() for v in ta])
                w=components(b,tb[k],lead,cap)[:,0]
                for row,c in zip(ix.itertuples(),w):
                    rows.append([name,lead,i,cap,tag,row.parent,row.origin,1+k/10,c])
    f=pd.DataFrame(rows,columns='service lead fold cap signal region period price paid'.split())
    write(f,'fitted',verify)
    d=pd.read_csv(D/'ledgers.csv')
    for (name,lead,cap),v in f.groupby(['service','lead','cap']):
        p=d[(d.service==name)&(d.lead==lead)&(d.cap==cap)]
        rng=np.random.default_rng(6621)
        for key,e in v.groupby('signal'):
            x=e.groupby('region').paid.sum()
            g=p[p.policy==('stale' if key=='stale' else 'fresh')].groupby(['region','seed']).paid.sum().unstack()
            assert x.index.equals(g.index)
            wt=rng.multinomial(len(g),np.ones(len(g))/len(g),10000)
            ws=rng.multinomial(6,np.ones(6)/6,10000)
            avg=g.mean(1).sum()
            lo,hi=np.quantile(100*(1-((wt@g.values)*ws).mean(1)/(wt@x.values)),[.025,.975])
            ranks.append([name,lead,cap,key,x.sum(),avg,100*(1-avg/x.sum()),lo,hi])
    z=pd.DataFrame(ranks,columns='service lead cap signal fitted ppo saved low high'.split())
    print(z.query('cap==1').round(3).to_string(index=False))
    write(z,'fitted_compare',verify)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)