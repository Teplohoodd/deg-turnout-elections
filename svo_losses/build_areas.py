"""Сборка: погибшие (Медиазона) -> муниципалитеты ИНИД -> стабильные районы (компоненты ТИК x муниципалитет) + выборы 2016/2021/2026."""
import pandas as pd,numpy as np,re,sys
from scipy.spatial import cKDTree
sys.path.insert(0,'.')
OUT=sys.argv[1]
EDATE=pd.Timestamp('2026-09-20')
exec(open('tik_muni.py').read().split("tik=c.drop_duplicates")[0])   # rnorm, words, stem, s (INID), mun, c
L=pd.read_csv('/tmp/tik_muni_links.csv')
FED={'москва','санкт-петербург','севастополь'}
s['mkey']=np.where(s.rk.isin(FED),'fed|'+s.rk,s.rk+'|'+s.municipality.fillna('').str.lower().str.replace('ё','е'))
# --- persons
p=pd.read_parquet('/tmp/persons.parquet')
def rz(x):
    x=rnorm(x); return {'днр':'донецкая народная республика','лнр':'луганская народная республика'}.get(x,x)
p['rk']=p.region_zona.map(rz)
NONRU={'иностранцы','укр','неизвестно','россия'}
m=pd.read_csv('/tmp/zona_settlement_match.csv',dtype={'oktmo':str})
s_by_id=s.set_index('id')
m['mkey']=s_by_id.loc[m.inid_id,'mkey'].values; m['rk_inid']=s_by_id.loc[m.inid_id,'rk'].values
p=p.drop(columns=['municipality','oktmo5','region_inid']).merge(m[['place_idx','mkey','rk_inid','inid_name']],on='place_idx',how='left')
p['geo']=np.where(p.place_idx<0,'no_home',np.where(p.rk.isin(NONRU),'non_russian','ok'))
# region mismatch: re-match within zona region
def xyz(lat,lon):
    la,lo=np.radians(lat),np.radians(lon); return np.c_[np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]
mis=(p.geo=='ok')&(p.rk!=p.rk_inid)
p['rematched']=False
for r,g in p[mis].groupby('rk'):
    if r in FED: p.loc[g.index,'mkey']='fed|'+r; p.loc[g.index,'rematched']=True; continue
    S=s[(s.rk==r)&s.latitude_dd.notna()]
    if len(S)==0: continue
    _,j=cKDTree(xyz(S.latitude_dd.values,S.longitude_dd.values)).query(xyz(g.lat.values,g.lon.values))
    p.loc[g.index,'mkey']=S.mkey.values[j]; p.loc[g.index,'rematched']=True
p['before_2026']=p.death_date<=EDATE
p['before_2024pres']=p.death_date<=pd.Timestamp('2024-03-17')
# --- components
import collections
par={}
def f(x):
    par.setdefault(x,x)
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
def un(a,b): par[f(a)]=f(b)
for _,r in L[L.mkey.notna()].iterrows(): un('u%d'%r.unit_id,'m'+r.mkey)
for _,r in c[c.rk.isin(FED)].drop_duplicates('unit_id').iterrows(): un('u%d'%r.unit_id,'mfed|'+r.rk)
nodes=list(par); comp={n:f(n) for n in nodes}
roots=sorted(set(comp.values())); aid={r:i+1 for i,r in enumerate(roots)}
u2a={int(n[1:]):aid[comp[n]] for n in nodes if n[0]=='u'}
m2a={n[1:]:aid[comp[n]] for n in nodes if n[0]=='m'}
p['area_id']=p.mkey.map(m2a)
# --- area attributes
s['area_id']=s.mkey.map(m2a)
s['urban']=s.type.isin(['г'])
A=s[s.area_id.notna()].groupby('area_id').agg(pop2020=('population','sum'),children2020=('children','sum'),n_settlements=('id','size'),
   urban_pop=('population',lambda x:x[s.loc[x.index,'urban']].sum()),
   lat=('latitude_dd',lambda x:np.average(x.fillna(x.mean()),weights=s.loc[x.index,'population'].fillna(0)+1)),
   lon=('longitude_dd',lambda x:np.average(x.fillna(x.mean()),weights=s.loc[x.index,'population'].fillna(0)+1)),
   municipalities=('municipality',lambda x:'; '.join(sorted(set(x.dropna())))[:500]))
A['adults2020']=A.pop2020-A.children2020; A['urban_share']=A.urban_pop/A.pop2020
ok=p[(p.geo=='ok')&p.area_id.notna()]
D=ok.groupby('area_id').agg(deaths_all=('idx','size'),deaths_pre2026=('before_2026','sum'),deaths_pre2024pres=('before_2024pres','sum'),
   inmates=('is_inmate','sum'),mobilized=('is_mobilized','sum'),volunteers=('is_volunteer','sum'),pmc=('is_pmc','sum'),deaths_date_unknown=('death_date',lambda x:x.isna().sum()))
pre=ok[ok.before_2026]
D2=pre.groupby('area_id').agg(inmates_pre2026=('is_inmate','sum'),mobilized_pre2026=('is_mobilized','sum'),volunteers_pre2026=('is_volunteer','sum'),pmc_pre2026=('is_pmc','sum'))
Y=ok.assign(y=ok.death_date.dt.year).pivot_table(index='area_id',columns='y',values='idx',aggfunc='size',fill_value=0).add_prefix('deaths_')
# elections
E=pd.read_csv('/mnt/project-files/analysis_svo/tik_units_elections_2016_2021_2026.csv')
E['area_id']=E.unit_id.map(u2a)
EA=E[E.area_id.notna()].groupby(['area_id','year'])[['n_tik','n_uik','voters','valid','invalid','er','kprf','ballots']].sum().reset_index()
EA['turnout']=EA.ballots/EA.voters; EA['er_share']=EA.er/EA.valid.where(EA.valid>0,EA.ballots)
W=EA.pivot(index='area_id',columns='year',values=['voters','ballots','er','kprf','turnout','er_share','n_uik'])
W.columns=[f'{a}_{b}' for a,b in W.columns]
reg=pd.concat([c.assign(area_id=c.unit_id.map(u2a)).groupby('area_id').region.first()])
units=pd.Series({a:[] for a in aid.values()})
for u,a in u2a.items(): units[a].append(u)
area=pd.DataFrame({'area_id':list(aid.values())}).set_index('area_id')
area['region']=reg; area['unit_ids']=units.map(lambda x:' '.join(map(str,sorted(x))))
area['n_units']=units.map(len)
area['tik_names_2026']=c[c.year==2026].assign(area_id=c.unit_id.map(u2a)).groupby('area_id').tik.agg(lambda x:'; '.join(x)[:400])
area=area.join(A).join(D).join(D2).join(Y).join(W)
dc=[x for x in area.columns if x.startswith(('deaths','inmates','mobilized','volunteers','pmc'))]
area[dc]=area[dc].fillna(0).astype(int)
area['federal_city']=area.region.isin(['город Москва','город Санкт-Петербург','город Севастополь'])
area['in_all_years']=area[['voters_2016','voters_2021','voters_2026']].notna().all(axis=1)&area.pop2020.notna()
area.loc[area.adults2020<=0,['pop2020','children2020','adults2020','urban_share']]=np.nan
area['deaths_pre2026_per1000_adults']=area.deaths_pre2026/area.adults2020*1000
area['deaths_pre2026_per1000_voters2021']=area.deaths_pre2026/area.voters_2021*1000
area=area.reset_index()
area.to_csv(f'{OUT}/svo_areas_2016_2026.csv',index=False)
p['area_id']=p.area_id.astype('Int64')
cols=['idx','death_date','region_zona','geo','zona_name','lat','lon','mkey','rematched','area_id','types','is_inmate','is_mobilized','is_volunteer','is_pmc','is_conscript']
p[cols].rename(columns={'zona_name':'home_settlement','mkey':'municipality_key'}).to_csv(f'{OUT}/svo_deaths_persons.csv.gz',index=False)
pd.DataFrame([(u,a) for u,a in u2a.items()],columns=['unit_id','area_id']).to_csv(f'{OUT}/svo_unit_to_area.csv',index=False)
L.to_csv(f'{OUT}/svo_tik_municipality_links.csv',index=False)
# --- report
ru=p[p.geo=='ok']
print('persons',len(p),'| no home',(p.geo=='no_home').sum(),'| non-russian region',(p.geo=='non_russian').sum(),'| ok',len(ru))
print('ok persons in areas',ru.area_id.notna().mean(),' rematched',p.rematched.sum())
print('areas',len(area),' in_all_years',area.in_all_years.sum(),' voters2026 share in_all_years',area.loc[area.in_all_years,'voters_2026'].sum()/E[E.year==2026].voters.sum())
print('deaths (ok) in in_all_years areas share', area.loc[area.in_all_years,'deaths_all'].sum()/len(ru))
print(area[area.in_all_years][['deaths_pre2026_per1000_adults','turnout_2021','turnout_2026','er_share_2021','er_share_2026','urban_share']].describe().T)
print(area.n_units.value_counts().head(), area.sort_values('n_units').tail(5)[['region','n_units','municipalities']])
