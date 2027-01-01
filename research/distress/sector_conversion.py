"""Apply the hospital paper's fixed growth-conversion diagnostic to corporate revenue, not volume."""
from pathlib import Path
import io,argparse
import numpy as np,pandas as pd
def main(verify=False):
 for name in ['wider_healthcare','wider_pretax']:
    O=Path('results')/name;p=pd.read_csv(O/'annual_panel.csv')
    q=p[['ticker','year','end','rev','operating_income']].rename(columns={k:k+'_next' for k in ['end','rev','operating_income']})
    q.year-=1
    a=p.merge(q,on=['ticker','year'],validate='one_to_one')
    a=a[(pd.to_datetime(a.end_next)-pd.to_datetime(a.end)).dt.days.between(330,400)&(a.year+1).between(2022,2025)].copy()
    a['target_year']=a.year+1
    a['growth']=np.select([100*a.rev_next>105*a.rev,a.rev_next<=a.rev],['gt5','nonpositive'],default='small_positive')
    a['change_pp']=100*(a.operating_income_next/a.rev_next-a.operating_income/a.rev)
    a['loss1']=(a.change_pp< -1).astype(int);a['loss2']=(a.change_pp< -2).astype(int)
    a['initial_negative']=a.operating_income<0
    a['terminal_negative']=a.operating_income_next<0
    rng=np.random.default_rng(4319);out=[]
    for kind,label,g in [('all','all',a),*[('sector',k,d) for k,d in a.groupby('sector')],*[('year',k,d) for k,d in a.groupby('target_year')]]:
        for level,s in g.groupby('growth'):
            agg=s.groupby('ticker').loss1.agg(['sum','size'])
            idx=rng.integers(0,len(agg),size=(5000,len(agg)))
            b=agg['sum'].to_numpy()[idx].sum(axis=1)/agg['size'].to_numpy()[idx].sum(axis=1)
            out.append([kind,label,level,len(s),s.ticker.nunique(),s.loss1.mean(),*np.percentile(b,[2.5,97.5]),s.loss2.mean(),s.change_pp.median(),int(s.initial_negative.sum()),int((s.initial_negative&s.terminal_negative).sum())])
    d=pd.DataFrame(out,columns=['group','level','growth','n','issuers','loss1','lo','hi','loss2','median_change','negative_start','negative_both'])
    for file,data in [('conversion_pairs',a),('conversion_summary',d)]:
        if verify:pd.testing.assert_frame_equal(pd.read_csv(O/f'{file}.csv'),pd.read_csv(io.StringIO(data.to_csv(index=False))),atol=1e-9,rtol=1e-10)
        else:data.to_csv(O/f'{file}.csv',index=False)
    print(name);print(d.to_string(index=False))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');main(parser.parse_args().verify)
