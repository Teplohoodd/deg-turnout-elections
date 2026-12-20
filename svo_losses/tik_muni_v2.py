# v2: python tik_muni_v2.py <папка_сшивки> <вывод>
import pandas as pd,numpy as np,re,collections
import sys
c=pd.read_csv(sys.argv[1]+'/tik_crosswalk_2016_2026.csv')
s=pd.concat([pd.read_csv(f'/tmp/ext/russia_settlements/{f}',sep=';',dtype={'oktmo':str}) for f in ['settlements.csv','new-settlements.csv']]).drop_duplicates('id')
s['oktmo5']=s.oktmo.str[:5]
def rnorm(x):
    x=x.lower().replace('ё','е'); x=re.sub(r'\s*\(.*?\)','',x); x=re.sub(r'\s*-\s*','-',x)
    x=x.replace('город ','').replace('-кузбасс','').replace('-чувашия','').replace('республика карачаево-черкесия','карачаево-черкесская республика')
    return x.strip()
c['rk']=c.region.map(rnorm); s['rk']=s.region.map(rnorm)
print('regions w/o INID:',set(c.rk)-set(s.rk))
FED={'москва','санкт-петербург','севастополь'}
STOP={'кожуун','го','мр','муниципальное','образование','город-герой','город-курорт','районная','поселковая','окружная','городская','края','области','республики','автономного','кузбасса','район','района','муниципальный','муниципального','округ','округа','городской','городского','город','города','г','территориальная','избирательная','комиссия','тик','рп','пгт','поселок','посёлок','зато','р-н','мо','сельский','административный','внутригородской','внутригородского','территория','территории','и','№'}
LAT=str.maketrans('CcAaEeOoPpXxKkMHTB','СсАаЕеОоРрХхКкМНТВ')
def words(x):
    x=x.translate(LAT).lower().replace('ё','е'); x=re.sub(r'\(.*?\)',' ',x); x=re.sub(r'красноярского|краснодарского|алтайского|пермского|приморского|хабаровского|ставропольского|забайкальского|камчатского','',x); x=re.sub(r'[\d№]+',' ',x)
    return [w for w in re.split(r'[\s\.\,\(\)«»"]+',x) if w and w not in STOP]
END=r'(ская|ский|ское|ского|ской|цкая|цкий|цкое|ская|ая|ий|ый|ой|ое|ие|ые|ого|ому|а|я|ы|и|у|е)$'
def stem(w): return re.sub(END,'',w)
# municipalities
s['mkey']=s.rk+'|'+s.municipality.str.lower().str.replace('ё','е')
mun=s.groupby(['rk','mkey']).agg(name=('municipality',lambda x:x.mode()[0]),oktmo5=('oktmo5',lambda x:x.mode().iloc[0] if x.notna().any() else None),pop=('population','sum'),children=('children','sum'),n_settl=('id','size')).reset_index()
mun['is_city']=~mun.name.str.lower().str.contains(r'(ский|цкий|ской|ный|ный район|район|муниципальный)\b|ский |цкий ',regex=True)
mun['w']=mun.name.map(words)
mun['st']=mun.w.map(lambda ws:'-'.join(stem(w) for w in ws))
tik=c.drop_duplicates(['unit_id','year','tik']).copy()
def tik_key(t):
    tl=t.translate(LAT).lower().replace('ё','е')
    m=re.match(r'^[\d\s]*([а-я\-\s]+?)\s*,',tl)
    if m: return 'city_dist', '-'.join(stem(w) for w in words(m.group(1))), True
    city=bool(re.search(r'городск|\bг\.|\bгорода\b|\bгород\b',tl))
    m=re.search(r'(?:\bг\.|\bгорода\b|\bгород\b)\s*([а-я\-]+)',tl)
    if m: return 'city_dist', stem(m.group(1)), True
    ws=words(t)
    return 'main','-'.join(stem(w) for w in ws), city
links=[]
for (rk,uid,t),_ in tik.groupby(['rk','unit_id','tik']):
    if rk in FED: continue
    kind,st,city=tik_key(t)
    if not st: continue
    M=mun[mun.rk==rk]
    cand=M[M.st==st]
    if city:
        cc=M[M.is_city & M.st.map(lambda ms: ms.startswith(st) and len(ms)-len(st)<=3)]
        if len(cc)>=1: cand=cc
    if len(cand)==0:  # prefix match (Балашихинская ~ Балашиха; Новосибирска ~ Новосибирск)
        cand=M[[ (len(ms)>=4 and (st.startswith(ms) and len(st)-len(ms)<=4 or ms.startswith(st) and len(ms)-len(st)<=2)) for ms in M.st]]
    if len(cand)>1:
        pref=cand[cand.is_city==city]
        if len(pref)>=1: cand=pref
    if len(cand)>1:
        ex=cand[cand.st==st]
        if len(ex)==1: cand=ex
    if len(cand)==1: links.append((uid,rk,cand.mkey.iloc[0],t,cand.name.iloc[0],kind))
    elif 2<=len(cand)<=3:
        for _,cc in cand.iterrows(): links.append((uid,rk,cc.mkey,t,cc['name'],'multi'))
    else: links.append((uid,rk,None,t,';'.join(cand.name.tolist())[:200],'unmatched' if len(cand)==0 else 'ambiguous'))
L=pd.DataFrame(links,columns=['unit_id','rk','mkey','tik','municipality','rule'])
L.to_csv(sys.argv[2]+'/tik_muni_links.csv',index=False)
print(L.rule.value_counts())
U=c[c.year==2026].groupby('unit_id').voters.sum()
ok=L[L.mkey.notna()].unit_id.unique()
fedu=c[c.rk.isin(FED)].unit_id.unique()
print('units 2026 voters share linked:', U[U.index.isin(ok)].sum()/U.sum(), 'fed:',U[U.index.isin(fedu)].sum()/U.sum())
nl=set(U.index)-set(ok)-set(fedu)
print('unlinked units',len(nl)); 
print(L[L.unit_id.isin(nl)].groupby('rk').size().sort_values(ascending=False).head(20))
print(L[L.unit_id.isin(nl)].head(0)[['rk','tik','municipality','rule']].to_string())
