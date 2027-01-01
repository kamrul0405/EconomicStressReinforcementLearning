from market_panel import *
def flags():
    d=pd.concat([pd.read_csv(Path('results')/x/'ytd_audit.csv') for x in ['market','market_challenge']])
    out=[]
    for t,g in d.groupby('ticker'):
        j=json.load(gzip.open(secpath(t),'rt'))['facts']['us-gaap']
        for field,tags in [('sales',RT),('ocf',CF),('spend',INV)]:
            index=defaultdict(dict)
            for tag in tags:
                for r in j.get(tag,{}).get('units',{}).get('USD',[]):
                    index[r.get('start'),r['end'],r['accn']][tag]=r['val']
            for r in g.itertuples():
                choices=index[r.start,r.end,r.accession]
                v=getattr(r,field)
                for tag,val in choices.items():
                    if abs(val-v)>.1*max(1,abs(v)):
                        out.append([t,r.end,r.q,r.accession,field,getattr(r,field+'_tag'),v,tag,val])
    a=pd.DataFrame(out,columns='ticker end q accession field tag val alternative amount'.split())
    print(a.groupby(['ticker','field']).end.agg(['min','max','size']).to_string())
    print(a.query('q==4 and amount>val').drop_duplicates(['ticker','field']).to_string(index=False))
    return a
if __name__=='__main__':flags()