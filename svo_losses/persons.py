import pandas as pd,numpy as np,json,glob,os
u=json.load(open('/tmp/zona/urls.json.br'))
n=len(u)
p=pd.DataFrame({'idx':range(n),'slug':u})
dm=pd.read_csv('/tmp/zona/death_markers.csv.br'); p['death_day']=dm['day'].where(dm['day']>=0).values
p['death_date']=pd.Timestamp('2022-02-24')+pd.to_timedelta(p.death_day,unit='D')
p['place_idx']=np.load('/tmp/place.npy')
reg=np.array([None]*n,dtype=object); typ={}
for f in glob.glob('/tmp/zona_api/lists/*.json'):
    k,v=os.path.basename(f)[:-5].split('__',1)
    ids=[x['id'] for x in json.load(open(f))]
    if k=='region': reg[ids]=v
    else:
        for i in ids: typ.setdefault(i,[]).append(v)
p['region_zona']=reg
p['types']=[';'.join(sorted(typ.get(i,[]))) for i in range(n)]
for t in ['заключенные','мобилизованные','добровольцы','ЧВК','срочники']:
    p['is_'+{'заключенные':'inmate','мобилизованные':'mobilized','добровольцы':'volunteer','ЧВК':'pmc','срочники':'conscript'}[t]]=p.types.str.contains(t)
m=pd.read_csv('/tmp/zona_settlement_match.csv',dtype={'oktmo':str,'oktmo5':str})
p=p.merge(m[['place_idx','zona_name','lat','lon','region_inid','municipality','oktmo5','dist_km']],on='place_idx',how='left')
p.to_parquet('/tmp/persons.parquet',index=False)
print(p.region_zona.isna().sum(), (p.types=='').sum())
print(p[['is_inmate','is_mobilized','is_volunteer','is_pmc','is_conscript']].mean())
print(p.types.str.count(';').value_counts().head())
print(p.region_zona.value_counts().head(8))
