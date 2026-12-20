#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-20 17:40 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_2450rsycrtzanrcbmmj4hqkpgk · succeeded ─────────────────────────────────────────────
import importlib
for m in ['numpy','pandas','pyarrow','numcodecs','statsmodels','requests','linearmodels','pyfixest']:
    try: importlib.import_module(m); print(m,'ok')
    except Exception as e: print(m,'NO')
import os; print(os.getcwd(), os.environ.get('CS_WORKDIR'))

# ── cell 2 · run_pmhpkzvpczv9nntbvv1pv4xmca · succeeded ─────────────────────────────────────────────
import numpy as np, pandas as pd, requests, numcodecs, json, os, zipfile, io
from concurrent.futures import ThreadPoolExecutor
BASE='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
CACHE=os.path.join(os.environ['CS_WORKDIR'],'.cache'); os.makedirs(CACHE,exist_ok=True)
meta=requests.get(BASE+'.zmetadata').json()['metadata']
def getarr(name):
    za=meta[name+'/.zarray']; out=[]
    n=za['shape'][0]; c=za['chunks'][0]
    for i in range((n+c-1)//c):
        raw=requests.get(f'{BASE}{name}/{i}').content
        out.append(np.frombuffer(numcodecs.get_codec(za['compressor']).decode(raw),dtype=za['dtype']))
    return np.concatenate(out)[:n]
lat=getarr('latitude'); lon=getarr('longitude')
print(lat[:3],lat[-1],lon[:3],lon[-1], meta['total_precipitation/.zattrs'].get('units'))
# Kobak README on 2026 date
z=zipfile.ZipFile('/mnt/project-files/data/raw/2026.csv.zip')
print(open('/mnt/project-files/data/raw/kobak_data_README.md').read().split('### Parliamentary election 2026')[1][:800])

# ── cell 3 · run_wktz6b8emcs2q52ap48kaqvsky · succeeded ─────────────────────────────────────────────
from datetime import datetime, timedelta
T0=datetime(1900,1,1)
# Russia bbox: lat 41..78, lon 19..190 (wrap)
ilat=np.where((lat>=41)&(lat<=78))[0]
lon_ext=np.where(lon<180,lon,lon)  # 0..360
ilon=np.where((lon>=19)&(lon<=190-0.01) | (lon>=0)&(lon<=10))[0]  # lon in 0..360; 180..190 = -180..-170
ilon=np.where((lon>=19)&(lon<=190))[0]
ELECT={'2016':['2016-09-18'],'2021':['2021-09-17','2021-09-18','2021-09-19'],'2026':['2026-09-18','2026-09-19','2026-09-20'],
       '2011':['2011-12-04'],'2018':['2018-03-18'],'2024':['2024-03-15','2024-03-16','2024-03-17']}
def hours_for(days):
    d0=datetime.fromisoformat(days[0]); d1=datetime.fromisoformat(days[-1])
    s=d0-timedelta(hours=4); e=d1+timedelta(hours=18)
    h=[]; t=s
    while t<=e: h.append(int((t-T0).total_seconds()//3600)); t+=timedelta(hours=1)
    return h
def fetch(var,h):
    fn=f'{CACHE}/era5_{var}_{h}.npy'
    if os.path.exists(fn): return
    za=meta[var+'/.zarray']
    for k in range(4):
        try:
            r=requests.get(f'{BASE}{var}/{h}.0.0',timeout=60); r.raise_for_status(); break
        except Exception as ex: err=ex
    else: print('fail',var,h,err); return
    a=np.frombuffer(numcodecs.get_codec(za['compressor']).decode(r.content),dtype='<f4').reshape(721,1440)
    np.save(fn,a[np.ix_(ilat,ilon)])
jobs=[(v,h) for y,d in ELECT.items() for h in hours_for(d) for v in ['total_precipitation','2m_temperature']]
print(len(jobs))
with ThreadPoolExecutor(16) as ex: list(ex.map(lambda j: fetch(*j), jobs))
print(len([f for f in os.listdir(CACHE) if f.startswith('era5_')]))

# ── cell 4 · run_6pckm12vtsrcdmpz1w439jfmhd · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    A=pd.read_csv('/mnt/project-files/analysis_svo/v2/svo_areas_2016_2026.csv')
    A=A[A.in_all_years==True].copy()
    TZ={2:['Калининград'],4:['Самарск','Удмурт','Астрахан','Саратов','Ульянов'],
        5:['Башкорт','Курган','Оренбург','Пермск','Свердлов','Тюменск','Челябин','Ханты','Ямало'],6:['Омская'],
        7:['Алтайский','Республика Алтай','Кемеров','Новосибир','Томская','Красноярск','Тыва','Хакас'],8:['Иркутск','Бурят'],
        9:['Забайкал','Амурская','Саха'],10:['Примор','Хабаров','Еврей'],11:['Магадан','Сахалин'],12:['Камчат','Чукот']}
    def tzof(r):
        for k,v in TZ.items():
            if any(s in r for s in v): return k
        return 3
    A['utc']=A.region.map(tzof)
    print(A.utc.value_counts().sort_index().to_dict())
    glat=lat[ilat]; glon=lon[ilon]
    A['gi']=[int(np.argmin(abs(glat-x))) for x in A.lat]; A['gj']=[int(np.argmin(abs(glon-(x%360)))) for x in A.lon]
    def load(var,h): return np.load(f'{CACHE}/era5_{var}_{h}.npy')
    rows=[]
    for y,days in ELECT.items():
        for di,d in enumerate(days):
            d0=datetime.fromisoformat(d)
            for off in sorted(A.utc.unique()):
                m=A.utc==off
                # local 08:00-20:00 -> hourly accum ending at local 09..20
                hrs=[int((d0+timedelta(hours=hh-off)-T0).total_seconds()//3600) for hh in range(9,21)]
                P=sum(load('total_precipitation',h) for h in hrs)*1000
                Tm=np.mean([load('2m_temperature',h) for h in hrs],axis=0)-273.15
                sub=A[m]
                for aid,i,j in zip(sub.area_id,sub.gi,sub.gj):
                    # 3x3 cell mean (~75 km) to smooth point noise
                    rows.append((y,di,len(days),aid,P[max(i-1,0):i+2,max(j-1,0):j+2].mean(),P[i,j],Tm[i,j]))
except Exception:
    __import__("builtins").print("cell 4 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 5 · run_58mhwy4eyb9t81ggteqwk16n28 · succeeded ─────────────────────────────────────────────
rows=[]
for y,days in ELECT.items():
    for di,d in enumerate(days):
        d0=datetime.fromisoformat(d)
        for off in sorted(A.utc.unique()):
            off=int(off); m=A.utc==off
            hrs=[int((d0+timedelta(hours=hh-off)-T0).total_seconds()//3600) for hh in range(9,21)]
            P=sum(load('total_precipitation',h) for h in hrs)*1000
            Tm=np.mean([load('2m_temperature',h) for h in hrs],axis=0)-273.15
            sub=A[m]
            for aid,i,j in zip(sub.area_id,sub.gi,sub.gj):
                rows.append((y,di,len(days),aid,P[max(i-1,0):i+2,max(j-1,0):j+2].mean(),P[i,j],Tm[i,j]))
W=pd.DataFrame(rows,columns=['year','day','ndays','area_id','prec3','prec','temp']).sort_values(['year','area_id','day'])
g=W.groupby(['year','area_id'])
Wa=g.agg(prec=('prec','sum'),prec3=('prec3','sum'),temp=('temp','mean'),prec_last=('prec','last'),ndays=('ndays','first')).reset_index()
Wa['prec_day']=Wa.prec/Wa.ndays
Wa.to_csv(f'{CACHE}/weather_areas.csv',index=False)
print(Wa.groupby('year')[['prec_day','prec_last','temp']].describe().T.round(2).to_string())

# ── cell 6 · run_rg8zjkrde14jz9rk4scfbmrdve · succeeded ─────────────────────────────────────────────
import pyarrow
U=pd.read_parquet('/mnt/project-files/data/elections_uik_2011_2021.parquet',
    columns=['year','region','tik','uik','is_deg','voters_registered','valid','invalid','er_votes'])
U=U[U.year.isin([2016,2021])&(U.is_deg!=True)]
z=pd.read_csv(zipfile.ZipFile('/mnt/project-files/data/raw/2026.csv.zip').open('2026.csv'))
erc=[c for c in z.columns if 'ЕДИНАЯ РОССИЯ' in c][0]
z26=pd.DataFrame({'year':2026,'region':z.region,'tik':z.tik,'uik':z.uik,'voters_registered':z.registered,
                  'valid':z.valid,'invalid':z.invalid,'er_votes':z[erc]})
U=pd.concat([U.drop(columns='is_deg'),z26],ignore_index=True)
X=pd.read_csv('/mnt/project-files/analysis_svo/v2/tik_crosswalk_2016_2026.csv')
ua=pd.read_csv('/mnt/project-files/analysis_svo/v2/svo_unit_to_area.csv')
X=X.merge(ua,on='unit_id')
U=U.merge(X[['year','region','tik','area_id']],on=['year','region','tik'],how='left')
print(U.groupby('year').apply(lambda d:(d.area_id.notna()*d.voters_registered).sum()/d.voters_registered.sum()).round(3).to_dict())
U=U[U.area_id.notna()&(U.voters_registered>0)]
U['ballots']=U.valid+U.invalid; U['to']=U.ballots/U.voters_registered; U['er']=U.er_votes/U.ballots.where(U.ballots>0)
U['flag']=((U.to>0.8)&(U.er>0.7)).astype(int)
ai=U.groupby(['year','area_id']).apply(lambda d:pd.Series({'flagshare':(d.flag*d.voters_registered).sum()/d.voters_registered.sum(),
   'to_clean':d.loc[d.flag==0,'ballots'].sum()/max(d.loc[d.flag==0,'voters_registered'].sum(),1),
   'v_clean':d.loc[d.flag==0,'voters_registered'].sum()})).reset_index()
print(ai.groupby('year').flagshare.describe().round(3))

# ── cell 7 · run_axffs9eg8p60fpvbarm1t22naa · failed — left out: it did not succeed, so a re-run skips it ──

# ── cell 8 · run_grv7qjt1enx1xhfy7qwh8hgsev · succeeded ─────────────────────────────────────────────
def fe_reg(df,y,xs,w='voters',fes=('area_id','ry'),cl='region'):
    df=df.dropna(subset=[y]+xs+([w] if w else [])).copy()
    if w: df=df[df[w]>0]
    df=df[df.groupby('area_id').year.transform('count')>1]
    ww=df[w].astype(float) if w else pd.Series(1.0,index=df.index)
    D=demean(df,[y]+xs,list(fes),ww)
    return sm.WLS(D[y],D[xs],weights=ww).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df[cl])[0]})
print(P[['turnout','rain','temp','voters','flag_loo','to_clean','v_clean']].isna().sum().to_dict())
out=[]
SPECS={'явка, веса=избиратели':('turnout',['rain','temp'],'voters'),
       'явка, без весов':('turnout',['rain','temp'],None),
       'явка × аномальность (LOO>0.2)':('turnout',['rain','rain_x_anom','temp','temp_x_anom'],'voters'),
       'явка на УИК без флага':('to_clean',['rain','temp'],'v_clean'),
       'доля ЕР':('er',['rain','temp'],'voters')}
for spec,(y,xs,w) in SPECS.items():
    r=fe_reg(P,y,xs,w)
    for x in xs: out.append((spec,x,r.params[x],r.bse[x],r.pvalues[x],int(r.nobs)))
R=pd.DataFrame(out,columns=['spec','var','coef','se','p','n']); print(R.round(3).to_string())
D=demean(P,['rain','temp'],['area_id','ry'],pd.Series(1.0,index=P.index)); print('within SD rain, temp:',D.std().round(2).to_dict(),'raw SD',P[['rain','temp']].std().round(2).to_dict())
print(P.drop_duplicates('area_id').anom.value_counts().to_dict())

# ── cell 9 · run_5wvj1jfk9e9k7qr4b44ee261v7 · succeeded ─────────────────────────────────────────────
P['rain_any']=(P.rain>1).astype(int); P['lrain']=np.log1p(P.rain); P['lrain_x_anom']=P.lrain*P.anom
P['rain_any_x_anom']=P.rain_any*P.anom
out=[]
S2={'явка: мм/день':('turnout',['rain','temp']),
    'явка: log(1+мм)':('turnout',['lrain','temp']),
    'явка: дождь >1 мм/день':('turnout',['rain_any','temp']),
    'явка: мм × аномальность':('turnout',['rain','rain_x_anom','temp','temp_x_anom']),
    'явка: log × аномальность':('turnout',['lrain','lrain_x_anom','temp','temp_x_anom']),
    'явка: >1мм × аномальность':('turnout',['rain_any','rain_any_x_anom','temp','temp_x_anom']),
    'явка на УИК без флага: мм':('to_clean',['rain','temp']),
    'доля ЕР: мм':('er',['rain','temp'])}
for spec,(y,xs) in S2.items():
    r=fe_reg(P,y,xs,None)
    for x in xs[:2]: out.append((spec,x,r.params[x],r.bse[x],r.pvalues[x]))
print(pd.DataFrame(out,columns=['spec','var','coef','se','p']).round(3).to_string())
# по годам: кросс-секция с FE региона, контроль прошлой явки не нужен — только регион FE
for y in [2016,2021,2026]:
    d=P[P.year==y]
    r=fe_reg(d.assign(year=0,area_id=d.region+'_'),'turnout',['rain','temp'],None,fes=('ry',))
    print(y,'cross-section region FE: rain',round(r.params['rain'],3),'se',round(r.bse['rain'],3))

# ── cell 10 · run_bnp8pefesvabmn3m5jvr2v4xq2 · succeeded ────────────────────────────────────────────
PLAC={}
for y in ['2016','2021','2026']:
    for sh in [-7,7]:
        PLAC[f'{y}_{sh:+d}']=[(datetime.fromisoformat(d)+timedelta(days=sh)).date().isoformat() for d in ELECT[y]]
jobs=[(v,h) for d in PLAC.values() for h in hours_for(d) for v in ['total_precipitation','2m_temperature']]
with ThreadPoolExecutor(16) as ex: list(ex.map(lambda j: fetch(*j), jobs))
def weather(days):
    rows=[]
    for di,d in enumerate(days):
        d0=datetime.fromisoformat(d)
        for off in sorted(A.utc.unique()):
            off=int(off); sub=A[A.utc==off]
            hrs=[int((d0+timedelta(hours=hh-off)-T0).total_seconds()//3600) for hh in range(9,21)]
            Pp=sum(load('total_precipitation',h) for h in hrs)*1000
            Tm=np.mean([load('2m_temperature',h) for h in hrs],axis=0)-273.15
            rows+= [(aid,Pp[i,j],Tm[i,j]) for aid,i,j in zip(sub.area_id,sub.gi,sub.gj)]
    w=pd.DataFrame(rows,columns=['area_id','prec','temp']).groupby('area_id').mean()
    return w
for sh in [-7,7]:
    pw=pd.concat([weather(PLAC[f'{y}_{sh:+d}']).assign(year=int(y)) for y in ['2016','2021','2026']]).reset_index()
    Q=P.drop(columns=['rain','temp']).merge(pw.rename(columns={'prec':'rain','temp':'temp'}),on=['year','area_id'])
    Q['rain_any']=(Q.rain>1).astype(int); Q['rain_x_anom']=Q.rain*Q.anom; Q['temp_x_anom']=Q.temp*Q.anom
    for xs in (['rain','temp'],['rain_any','temp'],['rain','rain_x_anom','temp','temp_x_anom']):
        r=fe_reg(Q,'turnout',xs,None); print('placebo',sh,'days',xs[:2],r.params[xs[:2]].round(3).to_dict(),'p',r.pvalues[xs[:2]].round(3).to_dict())
    print('corr real vs placebo rain:',round(np.corrcoef(P.sort_values(['year','area_id']).rain, Q.sort_values(['year','area_id']).rain)[0,1],3))

# ── cell 11 · run_eg1q0y4j5q7qjqb36smyhvad7z · succeeded ────────────────────────────────────────────
U['num']=U.uik.astype(str).str.extract(r'(\d+)')[0]
U=U[U.num.notna()]
U['key']=U.region+'|'+U.area_id.astype(int).astype(str)+'|'+U.num
U=U[~U.duplicated(['year','key'],keep=False)]
s=U.groupby('key').flag.transform('sum'); n=U.groupby('key').flag.transform('count')
U=U[n>1].copy(); U['anomU']=(((s-U.flag)/(n-1))>=0.5).astype(int)
U=U.merge(Wa.assign(year=Wa.year.astype(int))[['year','area_id','prec_day','temp']],on=['year','area_id'])
U['to100']=U.to*100; U['ay']=U.area_id.astype(str)+'_'+U.year.astype(str); U['ry']=U.region+U.year.astype(str)
U['rain_any']=(U.prec_day>1).astype(int)
for v in ['prec_day','rain_any','temp']: U[v+'_xA']=U[v]*U.anomU
print('UIK-years',len(U),'UIK',U.key.nunique(),'anom share',U.anomU.mean().round(3))
def fe_reg2(df,y,xs,fes,cl,w=None):
    ww=pd.Series(1.0,index=df.index) if w is None else df[w].astype(float)
    D=demean(df,[y]+xs,fes,ww,it=100)
    return sm.WLS(D[y],D[xs],weights=ww).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df[cl])[0]})
Uc=U[U.voters_registered>=100]
for xs in (['prec_day_xA','temp_xA'],['rain_any_xA','temp_xA']):
    r=fe_reg2(Uc,'to100',xs,['key','ay'],'area_id'); print('UIK FE + район×год FE:',r.params.round(3).to_dict(),'se',r.bse.round(3).to_dict(),'p',r.pvalues.round(3).to_dict())
# main effect on clean UIKs and anomalous with region×year FE
for a in [0,1]:
    d=Uc[Uc.anomU==a]
    r=fe_reg2(d,'to100',['prec_day','temp'],['key','ry'],'region'); print('anomU',a,'n',len(d),'rain',round(r.params['prec_day'],3),'se',round(r.bse['prec_day'],3),'p',round(r.pvalues['prec_day'],3))

# ── cell 12 · run_95shkzyt8dgsh7hvyynw5fwwvg · succeeded ────────────────────────────────────────────
Uc=Uc.copy(); Uc['rya']=Uc.ry+'_'+Uc.anomU.astype(str)
res=[]
for xs in (['prec_day_xA','temp_xA'],['rain_any_xA','temp_xA']):
    r=fe_reg2(Uc,'to100',xs,['key','ay','rya'],'region')
    res.append(r); print('UIK FE + район×год + регион×год×аномальный:',r.params.round(3).to_dict(),'se',r.bse.round(3).to_dict(),'p',r.pvalues.round(3).to_dict())
for a in [0,1]:
    d=Uc[Uc.anomU==a]
    r=fe_reg2(d,'to100',['rain_any','temp'],['key','ry'],'region'); print('anomU',a,'rain>1mm',round(r.params['rain_any'],3),'se',round(r.bse['rain_any'],3),'p',round(r.pvalues['rain_any'],3))
Uc[['year','region','area_id','key','anomU','to100','prec_day','rain_any','temp','voters_registered']].to_parquet(f'{CACHE}/uik_panel.parquet')
P.to_csv(f'{CACHE}/area_panel.csv',index=False)

# ── cell 13 · run_pf9a86a269jjh781wr0kn9b6w3 · succeeded ────────────────────────────────────────────
import shutil
rep='''# Погода в день голосования и явка: разведка (v0, 20.12.2026)

## Данные
- Погода: ERA5 (ECMWF), почасовые осадки и температура 2 м, сетка 0,25°, копия Google ARCO-ERA5 (`gcp-public-data-arco-era5`, zarr v3). Агрегирую часы голосования 08:00–20:00 местного времени (часовой пояс по региону) в ячейке ERA5 у центра района; для 3-дневных выборов (2021, 2026) осадки — среднее в день за три дня.
- Выборы: Госдума 2016, 2021, 2026; 2 120 районов (ТИК×муниципалитет) из `analysis_svo/v2`, УИК без ДЭГ.
- Скачаны и посчитаны также 2011, 2018, 2024 (`weather_areas.csv`), но в оценки пока не вошли: для них нет сшивки ТИК с районами.

## Оценки (явка в п.п.; ФЭ района и регион×год; кластеры по регионам)
Панель районов, без весов:
- осадки, +1 мм/день: −0,23 (SE 0,06, p<0,001)
- дождливо (>1 мм/день): −0,91 (SE 0,29, p 0,002)
- log(1+мм): −0,69 (p 0,005)
- с весами по числу избирателей: −0,13 (p 0,32) — крупные города дают мало вариации
- доля ЕР: −0,08 на мм (p 0,27), эффекта нет
- температура: эффекта нет (−0,1, p 0,54)

Плацебо (погода за неделю до и через неделю после): все коэффициенты около нуля (−0,01…+0,09 на мм, p 0,08–0,89).

## Тест на приписки
Аномальность определяю по другим выборам (leave-one-out), чтобы она не зависела от погоды этого дня. Флаг УИК: явка >80% и ЕР >70%.
1. Районы (аномальный = в других годах >20% избирателей на флаговых УИК, 451 из 2 120): обычные −1,04 на дождливый день (p 0,001), аномальные −1,04+0,79 = −0,25; разница p 0,26 (на мм p 0,11). Направление ожидаемое, но не значимо.
2. УИК внутри района (91 922 УИК, 17,6% аномальных; ФЭ УИК, район×год, регион×год×тип): разность аномальные − обычные на мм −0,11 (p 0,009), на дождливый день −1,34 (p 0,12). То есть аномальные участки реагируют на дождь не слабее обычных.
3. Отдельно по типам (ФЭ УИК и регион×год): обычные −1,55 (p 0,002), аномальные −1,14 (p 0,011).

## Вывод
Дождь снижает явку примерно на 1–1,5 п.п. в дождливый день; результат проходит плацебо. Тест на приписки пока противоречив: на уровне районов аномальные «не реагируют», внутри районов реагируют так же. Вероятная причина: флаг «явка>80% и ЕР>70%» смешивает приписки с настоящей высокой сельской явкой.

## Что усилит работу
1. Добавить 2011, 2018, 2024 (погода уже есть, нужна сшивка ТИК): мощность растёт примерно вдвое. В 2018 и 2024 выборы мартовские, так что есть и снег.
2. Аномальность по Шпилькину (избыток явки над «чистым» ядром региона) и по целым процентам вместо грубого флага.
3. Предсказание: при вбросах в дождь в аномальных УИК растёт доля ЕР, потому что приписанные голоса не мокнут.
'''
os.makedirs('weather',exist_ok=True); open('weather/REPORT_v0.md','w').write(rep)
Wa.to_csv('weather/weather_areas.csv',index=False)
os.makedirs('/mnt/project-files/analysis_weather',exist_ok=True)
for f in ['REPORT_v0.md','weather_areas.csv']: shutil.copy('weather/'+f,'/mnt/project-files/analysis_weather/'+f)
print(os.listdir('/mnt/project-files/analysis_weather'))

# ── cell 14 · run_0pfbpjx71hxxz3hxn0rp100pxt · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    print('P' in globals(), 'weather' in globals())
    P['yr']=P.year.astype(str)
except Exception:
    __import__("builtins").print("cell 14 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 15 · run_j2rva7gskd2ssx3kk6ft330y1g · succeeded ────────────────────────────────────────────
import numpy as np, pandas as pd, os, shutil, requests, numcodecs
import statsmodels.api as sm
from datetime import datetime, timedelta
CACHE=os.path.join(os.environ['CS_WORKDIR'],'.cache')
print(len([f for f in os.listdir(CACHE) if f.startswith('era5_')]), os.path.exists(f'{CACHE}/area_panel.csv'))
BASE='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
meta=requests.get(BASE+'.zmetadata').json()['metadata']
def getarr(name):
    za=meta[name+'/.zarray']; raw=requests.get(f'{BASE}{name}/0').content
    return np.frombuffer(numcodecs.get_codec(za['compressor']).decode(raw),dtype=za['dtype'])[:za['shape'][0]]
lat=getarr('latitude'); lon=getarr('longitude')
ilat=np.where((lat>=41)&(lat<=78))[0]; ilon=np.where((lon>=19)&(lon<=190))[0]; glat=lat[ilat]; glon=lon[ilon]
T0=datetime(1900,1,1)
ELECT={'2016':['2016-09-18'],'2021':['2021-09-17','2021-09-18','2021-09-19'],'2026':['2026-09-18','2026-09-19','2026-09-20']}
A=pd.read_csv('/mnt/project-files/analysis_svo/v2/svo_areas_2016_2026.csv'); A=A[A.in_all_years==True].copy()
TZ={2:['Калининград'],4:['Самарск','Удмурт','Астрахан','Саратов','Ульянов'],5:['Башкорт','Курган','Оренбург','Пермск','Свердлов','Тюменск','Челябин','Ханты','Ямало'],6:['Омская'],
    7:['Алтайский','Республика Алтай','Кемеров','Новосибир','Томская','Красноярск','Тыва','Хакас'],8:['Иркутск','Бурят'],9:['Забайкал','Амурская','Саха'],10:['Примор','Хабаров','Еврей'],11:['Магадан','Сахалин'],12:['Камчат','Чукот']}
A['utc']=A.region.map(lambda r: next((k for k,v in TZ.items() if any(s in r for s in v)),3))
A['gi']=[int(np.argmin(abs(glat-x))) for x in A.lat]; A['gj']=[int(np.argmin(abs(glon-(x%360)))) for x in A.lon]
def load(var,h): return np.load(f'{CACHE}/era5_{var}_{h}.npy')
def weather(days):
    rows=[]
    for d in days:
        d0=datetime.fromisoformat(d)
        for off in sorted(A.utc.unique()):
            off=int(off); sub=A[A.utc==off]
            hrs=[int((d0+timedelta(hours=hh-off)-T0).total_seconds()//3600) for hh in range(9,21)]
            Pp=sum(load('total_precipitation',h) for h in hrs)*1000
            Tm=np.mean([load('2m_temperature',h) for h in hrs],axis=0)-273.15
            rows+=[(aid,Pp[i,j],Tm[i,j]) for aid,i,j in zip(sub.area_id,sub.gi,sub.gj)]
    return pd.DataFrame(rows,columns=['area_id','prec','temp']).groupby('area_id').mean()
P=pd.read_csv(f'{CACHE}/area_panel.csv'); P['yr']=P.year.astype(str)
def demean(df,cols,fes,w,it=200):
    D=df[cols].astype(float).copy()
    for _ in range(it):
        old=D.values.copy()
        for f in fes:
            D=D-(D.mul(w,axis=0)).groupby(df[f]).transform('sum').div(w.groupby(df[f]).transform('sum'),axis=0)
        if np.abs(D.values-old).max()<1e-9: break
    return D
def fe_reg(df,y,xs,fes,cl='region'):
    df=df.dropna(subset=[y]+xs).copy(); df=df[df.groupby('area_id').year.transform('count')>1]
    w=pd.Series(1.0,index=df.index); D=demean(df,[y]+xs,list(fes),w)
    return sm.OLS(D[y],D[xs]).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df[cl])[0]})
# sanity: reproduce earlier region×year estimate (-0.229)
print(round(fe_reg(P,'turnout',['rain','temp'],('area_id','ry')).params['rain'],3))
pl={}
for sh in [-7,7]:
    pw=pd.concat([weather([(datetime.fromisoformat(d)+timedelta(days=sh)).date().isoformat() for d in ELECT[y]]).assign(year=int(y)) for y in ELECT]).reset_index()
    Q=P.drop(columns=['rain','temp']).merge(pw.rename(columns={'prec':'rain'}),on=['year','area_id']); Q['rain_any']=(Q.rain>1).astype(int); pl[sh]=Q
FES={'только район':('area_id',),'район + год':('area_id','yr'),'район + регион×год':('area_id','ry')}
out=[]
for name,fes in FES.items():
    for lab,df in [('настоящая',P),('плацебо −7 дн.',pl[-7]),('плацебо +7 дн.',pl[7])]:
        row=[name,lab]
        for x in ['rain','rain_any']:
            r=fe_reg(df,'turnout',[x,'temp'],fes); row+=[r.params[x],r.bse[x],r.pvalues[x]]
        out.append(row)
T=pd.DataFrame(out,columns=['ФЭ','погода','мм','se_мм','p_мм','дождл','se_дождл','p_дождл'])
print(T.round(3).to_string())
os.makedirs('weather',exist_ok=True); T.round(4).to_csv('weather/fe_comparison.csv',index=False)
shutil.copy('weather/fe_comparison.csv','/mnt/project-files/analysis_weather/fe_comparison.csv')

# ── cell 16 · run_kvteywcfnq7hgsdvvwsm6y297a · succeeded ────────────────────────────────────────────
import zipfile, re
r18=pd.read_csv(zipfile.ZipFile('/mnt/project-files/data/raw/2018.csv.zip').open('2018.csv'))
r24=pd.read_csv(zipfile.ZipFile('/mnt/project-files/data/raw/2024.csv.zip').open('2024.csv'))
for d in (r18,r24): print(list(enumerate(d.columns))[:16])
U11=pd.read_parquet('/mnt/project-files/data/elections_uik_2011_2021.parquet')
print(U11.columns.tolist()); 
regs=set(pd.read_csv('/mnt/project-files/analysis_svo/v2/tik_crosswalk_2016_2026.csv').region)
print(sorted(set(r18.region)-regs)[:20]); print(sorted(set(r24.region)-regs)[:20]); print(sorted(set(U11[U11.year==2011].region)-regs))

# ── cell 17 · run_rbvw5t4jttb909b0xz5ayev1pw · succeeded ────────────────────────────────────────────
import zipfile
REG={'Кемеровская область':'Кемеровская область - Кузбасс'}
def std(df,year,reg_col='region'):
    c=df.columns
    o=pd.DataFrame({'year':year,'region':df[reg_col].replace(REG),'tik':df.tik,'num':df.uik.astype(str).str.extract(r'(\d+)')[0],
                    'voters':df[c[3]],'ballots':df[c[11]]+df[c[12]]})
    return o
U18=std(r18,2018); U24=std(r24,2024)
u11=U11[(U11.year==2011)&(U11.is_deg!=True)]
U11s=pd.DataFrame({'year':2011,'region':u11.region,'tik':u11.tik,'num':u11.uik_num.astype(str).str.extract(r'(\d+)')[0],'voters':u11.voters_registered,'ballots':u11.valid+u11.invalid})
# reference: 2016/2021/2026 UIK with area
ref=U11[U11.year.isin([2016,2021])&(U11.is_deg!=True)][['year','region','tik','uik_num','voters_registered']].rename(columns={'uik_num':'num','voters_registered':'voters'})
z=pd.read_csv(zipfile.ZipFile('/mnt/project-files/data/raw/2026.csv.zip').open('2026.csv'))
ref=pd.concat([ref,pd.DataFrame({'year':2026,'region':z.region,'tik':z.tik,'num':z.uik_num,'voters':z.registered})])
ref['num']=ref.num.astype(str).str.extract(r'(\d+)')[0]
X=pd.read_csv('/mnt/project-files/analysis_svo/v2/tik_crosswalk_2016_2026.csv').merge(pd.read_csv('/mnt/project-files/analysis_svo/v2/svo_unit_to_area.csv'),on='unit_id')
ref=ref.merge(X[['year','region','tik','area_id']],on=['year','region','tik'])
ref=ref[ref.area_id.isin(A.area_id)]
def norm(t): 
    t=str(t).lower().replace('ё','е'); t=re.sub(r'^\d+\s+','',t); t=re.sub(r'территориальная избирательная комиссия|тик','',t)
    return re.sub(r'[^а-я0-9]+',' ',t).strip()
X['nt']=X.tik.map(norm)
name_map=X[X.area_id.isin(A.area_id)].groupby(['region','nt']).area_id.agg(lambda s: s.iloc[0] if s.nunique()==1 else np.nan).dropna()
REFY={2011:[2016],2018:[2016,2021],2024:[2021,2026]}
maps={}; stats=[]
for y,Ut in [(2011,U11s),(2018,U18),(2024,U24)]:
    r=ref[ref.year.isin(REFY[y])].groupby(['region','num']).area_id.agg(lambda s: s.mode().iloc[0]).rename('a_num')
    t=Ut.merge(r,on=['region','num'],how='left')
    g=t.groupby(['region','tik'])
    def pick(d):
        m=d.dropna(subset=['a_num']); tot=d.voters.sum()
        if len(m)==0: return pd.Series({'a':np.nan,'cov':0,'share':0})
        vs=m.groupby('a_num').voters.sum(); 
        return pd.Series({'a':vs.idxmax(),'cov':m.voters.sum()/max(tot,1),'share':vs.max()/max(vs.sum(),1)})
    tm=g.apply(pick).reset_index()
    tm['nt']=tm.tik.map(norm); tm=tm.merge(name_map.rename('a_name').reset_index(),on=['region','nt'],how='left')
    num_ok=(tm['cov']>=0.5)&(tm.share>=0.7)
    tm['area_id']=np.where(num_ok,tm.a,tm.a_name)
    tm['rule']=np.where(num_ok,np.where(tm.a_name.isna()|(tm.a_name==tm.a),'num','num(name≠)'),np.where(tm.a_name.notna(),'name','none'))
    v=Ut.groupby(['region','tik']).voters.sum().rename('V').reset_index(); tm=tm.merge(v,on=['region','tik'])
    print(y, tm.groupby('rule').V.sum().div(tm.V.sum()).round(3).to_dict())
    maps[y]=tm[['region','tik','area_id','rule']]
# Build area panel for new years: only TIK with assigned area; area valid only if coverage of its voters vs reference is plausible
new=[]
for y,Ut in [(2011,U11s),(2018,U18),(2024,U24)]:
    t=Ut.merge(maps[y],on=['region','tik']).dropna(subset=['area_id'])
    a=t.groupby('area_id').agg(voters=('voters','sum'),ballots=('ballots','sum'),region=('region','first')).reset_index(); a['year']=y
    new.append(a)
N=pd.concat(new); N['turnout']=N.ballots/N.voters*100
# compare voters to 2016 voters per area: flag big mismatches (partial mapping)
v16=P[P.year==2016].set_index('area_id').voters
N['ratio16']=N.voters/N.area_id.map(v16)
print(N.groupby('year').ratio16.describe().round(2))

# ── cell 18 · run_saxf6ztvgww7yvrtnhsrz57svm · succeeded ────────────────────────────────────────────
from concurrent.futures import ThreadPoolExecutor
ELECT.update({'2011':['2011-12-04'],'2018':['2018-03-18'],'2024':['2024-03-15','2024-03-16','2024-03-17']})
def hours_for(days):
    d0=datetime.fromisoformat(days[0]); d1=datetime.fromisoformat(days[-1]); s=d0-timedelta(hours=4); e=d1+timedelta(hours=18)
    return [int((s+timedelta(hours=k)-T0).total_seconds()//3600) for k in range(int((e-s).total_seconds()//3600)+1)]
def fetch(var,h):
    fn=f'{CACHE}/era5_{var}_{h}.npy'
    if os.path.exists(fn): return
    za=meta[var+'/.zarray']
    for k in range(4):
        try: r=requests.get(f'{BASE}{var}/{h}.0.0',timeout=60); r.raise_for_status(); break
        except Exception as ex: err=ex
    else: print('fail',var,h,err); return
    a=np.frombuffer(numcodecs.get_codec(za['compressor']).decode(r.content),dtype='<f4').reshape(721,1440)
    np.save(fn,a[np.ix_(ilat,ilon)])
shift=lambda days,sh:[(datetime.fromisoformat(d)+timedelta(days=sh)).date().isoformat() for d in days]
jobs=[(v,h) for y in ['2011','2018','2024'] for sh in [0,-7,7] for h in hours_for(shift(ELECT[y],sh)) for v in ['total_precipitation','2m_temperature']]
with ThreadPoolExecutor(16) as ex: list(ex.map(lambda j: fetch(*j), jobs))
# panel of 6 elections
N2=N[(N.ratio16>0.6)&(N.ratio16<1.5)].copy()
base=pd.concat([P[['area_id','region','year','turnout','voters']],N2[['area_id','region','year','turnout','voters']]])
base['yr']=base.year.astype(str); base['ry']=base.region+base.yr
print(base.groupby('year').area_id.nunique().to_dict())
WX={}
for sh in [0,-7,7]:
    WX[sh]=pd.concat([weather(shift(ELECT[y],sh)).assign(year=int(y)) for y in ELECT]).reset_index().rename(columns={'prec':'rain'})
deg=pd.read_csv('/mnt/project-files/data/raw/2024-electronic-voting.csv'); print(deg.columns[:3].tolist(), len(deg))
base.to_csv(f'{CACHE}/base6.csv',index=False); pd.concat([w.assign(sh=s) for s,w in WX.items()]).to_csv(f'{CACHE}/weather6.csv',index=False)

# ── cell 19 · run_pknct254n0e195a1mbqrejmmxm · succeeded ────────────────────────────────────────────
degR24=set(deg.region.replace(REG)); degR21=set(U11.loc[(U11.year==2021)&(U11.deg_region_2021==True),'region'].unique())
print(len(degR24),len(degR21), len(degR24-set(base.region)))
def panel(sh):
    d=base.merge(WX[sh],on=['year','area_id']); d['rain_any']=(d.rain>1).astype(int); return d
FES={'район':('area_id',),'район + год':('area_id','yr'),'район + регион×год':('area_id','ry')}
def run(filt=None,label='все 6 выборов'):
    out=[]
    for name,fes in FES.items():
        for lab,sh in [('настоящая',0),('плацебо −7',-7),('плацебо +7',7)]:
            d=panel(sh)
            if filt is not None: d=filt(d)
            row=[label,name,lab]
            for x in ['rain','rain_any']:
                r=fe_reg(d,'turnout',[x,'temp'],fes); row+=[r.params[x],r.bse[x],r.pvalues[x]]
            row.append(int(r.nobs)); out.append(row)
    return pd.DataFrame(out,columns=['выборка','ФЭ','погода','мм','se_мм','p_мм','дождл','se_дождл','p_дождл','n'])
T6=run()
nodeg=lambda d: d[~(((d.year==2024)&d.region.isin(degR24))|((d.year==2021)&d.region.isin(degR21)))]
T6b=run(nodeg,'без регионов с ДЭГ')
T6c=run(lambda d:d[d.year.isin([2016,2021,2026,2011])],'только Госдума (2011–2026)')
TT=pd.concat([T6,T6b,T6c]); print(TT.round(3).to_string())
TT.round(4).to_csv('weather/fe_comparison_6elections.csv',index=False); shutil.copy('weather/fe_comparison_6elections.csv','/mnt/project-files/analysis_weather/')
print(panel(0).groupby('year')[['rain','temp']].agg(['mean','std']).round(2))

# ── cell 20 · run_xaw663mbq0s4703eke7csc2svt · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    print(all(k in globals() for k in ['U11','r18','r24','z','maps','X','base','WX','fe_reg']))
    def inc_col(df,pat): return [c for c in df.columns if pat in c][0]
    c18=r18.columns; c24=r24.columns
except Exception:
    __import__("builtins").print("cell 20 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 21 · run_drg663jh4rb1f7zg2vravpmf4d · succeeded ────────────────────────────────────────────
import subprocess, sys, os
os.makedirs('weather',exist_ok=True)
r=subprocess.run([sys.executable,'/mnt/project-files/analysis_weather/build_shpilkin6.py','/mnt/project-files','weather'],capture_output=True,text=True)
print(r.stdout[-3000:], r.stderr[-3000:])

# ── cell 22 · run_rqwkjk4dncnrdqnm1demzt9wvr · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import numpy as np, pandas as pd, os, shutil, statsmodels.api as sm
    CACHE=os.path.join(os.environ['CS_WORKDIR'],'.cache')
    AG=pd.read_csv('weather/area_shpilkin6.csv'); base=pd.read_csv(f'{CACHE}/base6.csv'); W6=pd.read_csv(f'{CACHE}/weather6.csv')
    AG=AG.merge(base[['year','area_id']],on=['year','area_id'])
    for c in ['ballots','inc','other','gen_s','exc_s','exc_t']: AG[c+'_p']=AG[c]/AG.voters*100
    for c in ['inc','other','gen_s']: AG['l_'+c]=np.log(AG[c].clip(lower=1))
    AG['l_exc_s']=np.log1p(AG.exc_s)
    AG['yr']=AG.year.astype(str); AG['ry']=AG.region+AG.yr
    AG['xs']=AG.exc_s/AG.ballots
    s=AG.groupby('area_id').xs.transform('sum'); n=AG.groupby('area_id').xs.transform('count')
    AG['xs_loo']=(s-AG.xs)/(n-1)
except Exception:
    __import__("builtins").print("cell 22 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 23 · run_qjvbtn876axj7y0t31wtkdxn7c · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    AG['xsh']=AG.exc_s/AG.ballots
    s=AG.groupby('area_id').xsh.transform('sum'); n=AG.groupby('area_id').xsh.transform('count')
    AG['xs_loo']=(s-AG.xsh)/(n-1)
    thr=AG.drop_duplicates('area_id').xs_loo.quantile(2/3); AG['anom']=(AG.xs_loo>thr).astype(int)
    print('areas',AG.area_id.nunique(),'obs',len(AG),'anom thr',round(thr,3))
    res=[]
    for fesn,fes in {'район + регион×год':('area_id','ry'),'район + год':('area_id','yr')}.items():
        for lab,sh in [('настоящая',0),('плацебо −7',-7),('плацебо +7',7)]:
            d=panel(sh)
            for on,y in OUTC.items():
                r=fe_reg(d,y,['rain','temp'],fes); a=fe_reg(d,y,['rain','rain_x_anom','temp','temp_x_anom'],fes)
                res.append((fesn,lab,on,r.params['rain'],r.pvalues['rain'],a.params['rain'],a.pvalues['rain'],a.params['rain_x_anom'],a.pvalues['rain_x_anom'],int(r.nobs)))
except Exception:
    __import__("builtins").print("cell 23 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 24 · run_yye2thk4vfdwm3c9n611m8brjm · succeeded ────────────────────────────────────────────
def demean(df,cols,fes,it=300):
    D=df[cols].astype(float).copy()
    for _ in range(it):
        old=D.values.copy()
        for f in fes: D=D-D.groupby(df[f]).transform('mean')
        if np.abs(D.values-old).max()<1e-9: break
    return D
def fe_reg(df,y,xs,fes):
    df=df.dropna(subset=[y]+xs); df=df[df.groupby('area_id').year.transform('count')>1]
    D=demean(df,[y]+xs,list(fes))
    return sm.OLS(D[y],D[xs]).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.region)[0]})
def panel(sh):
    d=AG.merge(W6[W6.sh==sh][['year','area_id','rain','temp']],on=['year','area_id']); d['rain_x_anom']=d.rain*d.anom; d['temp_x_anom']=d.temp*d.anom; return d
OUTC={'явка (бюллетени/избир.)':'ballots_p','за власть':'inc_p','не за власть':'other_p','«честные» (Шпилькин, доля)':'gen_s_p',
      '«избыток» (Шпилькин, доля)':'exc_s_p','«избыток» (Шпилькин, явка t0)':'exc_t_p','log голосов за власть':'l_inc','log голосов не за власть':'l_other'}
res=[]
for fesn,fes in {'район + регион×год':('area_id','ry'),'район + год':('area_id','yr')}.items():
    for lab,sh in [('настоящая',0),('плацебо −7',-7),('плацебо +7',7)]:
        d=panel(sh)
        for on,y in OUTC.items():
            r=fe_reg(d,y,['rain','temp'],fes); a=fe_reg(d,y,['rain','rain_x_anom','temp','temp_x_anom'],fes)
            res.append((fesn,lab,on,r.params['rain'],r.pvalues['rain'],a.params['rain'],a.pvalues['rain'],a.params['rain_x_anom'],a.pvalues['rain_x_anom'],int(r.nobs)))
T=pd.DataFrame(res,columns=['ФЭ','погода','исход','β_мм','p','β_обычные','p_обычн','β_аном−обычн','p_разн','n'])
pd.set_option('display.width',250); print(T.round(3).to_string())
T.round(4).to_csv('weather/shpilkin_rain_6elections.csv',index=False)
print(AG.groupby('anom')[['ballots_p','inc_p','exc_s_p']].mean().round(1))

# ── cell 25 · run_rn7ddcevr6ygncgtaysqf9z2qk · succeeded ────────────────────────────────────────────
import subprocess, sys
r=subprocess.run([sys.executable,'/mnt/project-files/analysis_weather/build_lines6.py','/mnt/project-files','/mnt/project-files/analysis_weather','weather'],capture_output=True,text=True)
print(r.stdout[-3000:], r.stderr[-2000:])

# ── cell 26 · run_7mejkt9hgavnw67nmaynvrtkse · succeeded ────────────────────────────────────────────
import numpy as np, pandas as pd, os, statsmodels.api as sm
CACHE=os.path.join(os.environ['CS_WORKDIR'],'.cache')
L=pd.read_csv('weather/area_lines6.csv'); base=pd.read_csv(f'{CACHE}/base6.csv'); W6=pd.read_csv(f'{CACHE}/weather6.csv')
L=L.merge(base[['year','area_id']],on=['year','area_id'])
L.loc[L.year==2026,['early','station','outside','portable']]=np.nan
L['other']=L.ballots-L.inc
L['lratio']=np.log(L.inc.clip(lower=1))-np.log(L.other.clip(lower=1))
L['inc_share']=L.inc/L.ballots*100
for c in ['station','outside','early','portable']: L[c+'_p']=L[c]/L.voters*100
L['outside_share']=L.outside/L.ballots*100
L['int_t_p']=L.int_t/L.n_big_t.where(L.n_big_t>0)*100; L['int_s_p']=L.int_s/L.n_big_s.where(L.n_big_s>0)*100
L['yr']=L.year.astype(str); L['ry']=L.region+L.yr
def demean(df,cols,fes,w,it=300):
    D=df[cols].astype(float).copy()
    for _ in range(it):
        old=D.values.copy()
        for f in fes: D=D-(D.mul(w,axis=0)).groupby(df[f]).transform('sum').div(w.groupby(df[f]).transform('sum'),axis=0)
        if np.abs(D.values-old).max()<1e-9: break
    return D
def fe_reg(df,y,xs,fes,w=None):
    df=df.dropna(subset=[y]+xs+([w] if w else [])); 
    if w: df=df[df[w]>0]
    df=df[df.groupby('area_id').year.transform('count')>1]
    ww=df[w].astype(float) if w else pd.Series(1.0,index=df.index)
    D=demean(df,[y]+xs,list(fes),ww)
    return sm.WLS(D[y],D[xs],weights=ww).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.region)[0]})
OUT={'T1 log(за власть) − log(не за власть)':('lratio',None),'T1 доля власти, %':('inc_share',None),
     'T2 в помещении, % избир.':('station_p',None),'T2 вне помещения (на дому), % избир.':('outside_p',None),
     'T2 вне помещения, % бюллетеней':('outside_share',None),'T2 досрочно, % избир.':('early_p',None),
     'T3 целая явка, % УИК':('int_t_p','n_big_t'),'T3 целая доля власти, % УИК':('int_s_p','n_big_s')}
res=[]
for fesn,fes in {'район + регион×год':('area_id','ry'),'район + год':('area_id','yr')}.items():
    for lab,sh in [('настоящая',0),('плацебо −7',-7),('плацебо +7',7)]:
        d=L.merge(W6[W6.sh==sh][['year','area_id','rain','temp']],on=['year','area_id'])
        for on,(y,w) in OUT.items():
            r=fe_reg(d,y,['rain','temp'],fes,w); res.append((fesn,lab,on,r.params['rain'],r.bse['rain'],r.pvalues['rain'],int(r.nobs)))
T=pd.DataFrame(res,columns=['ФЭ','погода','исход','β_мм','se','p','n'])
pd.set_option('display.width',250); print(T.round(4).to_string())
T.round(5).to_csv('weather/mechanism_tests.csv',index=False)
print(L.groupby('year')[['inc_share','outside_share','int_t_p','int_s_p']].mean().round(2))

# ── cell 27 · run_f8ch4pk75znwawhmq8ezrmf4j0 · succeeded ────────────────────────────────────────────
import pandas as pd, os, shutil
CACHE=os.path.join(os.environ['CS_WORKDIR'],'.cache'); D='/mnt/project-files/analysis_weather'
# панели
shutil.copy(f'{CACHE}/base6.csv',f'{D}/panel_turnout_6elections.csv')
shutil.copy(f'{CACHE}/weather6.csv',f'{D}/weather_6elections_with_placebo.csv')
shutil.copy(f'{CACHE}/area_panel.csv',f'{D}/panel_2016_2026_with_anomaly.csv')
def fmt(b,p,se=None):
    s=f"{b:+.2f}".replace('.',',').replace('-','−')
    return s+(f" ({'<0,001' if p<0.001 else f'{p:.3f}'.replace('.',',')})")
def tab_fe(path,sample=None):
    T=pd.read_csv(path)
    if sample: T=T[T['выборка']==sample]
    lines=['| ФЭ | Погода | β на 1 мм/день (p) | β дождливый день >1 мм (p) |','|---|---|---|---|']
    for _,r in T.iterrows(): lines.append(f"| {r['ФЭ']} | {r['погода']} | {fmt(r['мм'],r['p_мм'])} | {fmt(r['дождл'],r['p_дождл'])} |")
    return '\n'.join(lines)
t3=tab_fe(f'{D}/fe_comparison.csv')
t6={s:tab_fe(f'{D}/fe_comparison_6elections.csv',s) for s in pd.read_csv(f'{D}/fe_comparison_6elections.csv')['выборка'].unique()}
S=pd.read_csv(f'{D}/shpilkin_rain_6elections.csv')
ls=['| ФЭ | Погода | Исход | β на мм (p) | β обычные районы (p) | разность аномальные − обычные (p) |','|---|---|---|---|---|---|']
for _,r in S.iterrows(): ls.append(f"| {r['ФЭ']} | {r['погода']} | {r['исход']} | {fmt(r['β_мм'],r['p'])} | {fmt(r['β_обычные'],r['p_обычн'])} | {fmt(r['β_аном−обычн'],r['p_разн'])} |")
tS='\n'.join(ls)
Mx=pd.read_csv(f'{D}/mechanism_tests.csv')
lm=['| ФЭ | Погода | Исход | β на мм (SE) | p |','|---|---|---|---|---|']
for _,r in Mx.iterrows(): lm.append(f"| {r['ФЭ']} | {r['погода']} | {r['исход']} | {r['β_мм']:+.4f} ({r['se']:.4f}) | {r['p']:.3f} |".replace('.',','))
tM='\n'.join(lm)
open(f'{CACHE}/tables.md','w').write('\n\n'.join(['## T3\n'+t3]+[f'## T6 {k}\n'+v for k,v in t6.items()]+['## TS\n'+tS,'## TM\n'+tM]))
print(t3); print(list(t6))

# ── cell 28 · run_b1mff0chfsd00w4d1d1f5vb782 · succeeded ────────────────────────────────────────────
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/analysis_weather'); import importlib, era5lib; importlib.reload(era5lib)
from datetime import datetime, timedelta
CACHE=os.path.join(os.environ['CS_WORKDIR'],'.cache')
E=era5lib.ERA5(CACHE,'/mnt/project-files/analysis_svo/v2/svo_areas_2016_2026.csv')
shift=lambda days,sh:[(datetime.fromisoformat(d)+timedelta(days=sh)).date().isoformat() for d in days]
tp_h=[];tcc_h=[]
for y,days in era5lib.ELECT.items():
    for sh in (0,-7,7):
        dd=shift(days,sh); tp_h+=E.all_hours(dd,7,20); tcc_h+=E.all_hours(dd,8,20)
print(len(set(tp_h)),len(set(tcc_h)))
E.fetch_many('total_precipitation',tp_h)
E.fetch_many('total_cloud_cover',tcc_h)
rows=[]
for y,days in era5lib.ELECT.items():
    for sh in (0,-7,7):
        dd=shift(days,sh)
        w=pd.DataFrame({'rain':E.window(dd,'total_precipitation',9,20,'sum'),
                        'rain_early':E.window(dd,'total_precipitation',7,8,'sum'),
                        'rain_06_20':E.window(dd,'total_precipitation',7,20,'sum'),
                        'cloud':E.window(dd,'total_cloud_cover',8,20,'mean')})
        rows.append(w.reset_index().assign(year=int(y),sh=sh))
WX=pd.concat(rows); WX.to_csv(f'{CACHE}/weather_ext.csv',index=False)
old=pd.read_csv(f'{CACHE}/weather6.csv')
chk=WX.merge(old,on=['year','area_id','sh'],suffixes=('','_old'))
print('сверка с прежними осадками: max |разн.|',float((chk.rain-chk.rain_old).abs().max()))
print(WX[WX.sh==0].groupby('year')[['rain','rain_early','cloud']].mean().round(2))
print('corr (sh=0):'); print(WX[WX.sh==0][['rain','rain_early','cloud']].corr().round(2))

# ── cell 29 · run_bybfwj56eydbayte7nzavxvfsv · succeeded ────────────────────────────────────────────
import subprocess, sys, os
C=os.path.join(os.environ['CS_WORKDIR'],'.cache')
r=subprocess.run([sys.executable,'/mnt/project-files/analysis_weather/forecast_hres.py',C,'/mnt/project-files/analysis_svo/v2/svo_areas_2016_2026.csv',f'{C}/forecast_hres.csv'],capture_output=True,text=True)
print(r.stdout[-3000:], r.stderr[-3000:])

# ── cell 30 · run_vh84p8jzrx79m3pw43cj7svtet · succeeded ────────────────────────────────────────────
import numpy as np, pandas as pd, os, statsmodels.api as sm
C=os.path.join(os.environ['CS_WORKDIR'],'.cache')
base=pd.read_csv(f'{C}/base6.csv'); WX=pd.read_csv(f'{C}/weather_ext.csv'); W6=pd.read_csv(f'{C}/weather6.csv'); FC=pd.read_csv(f'{C}/forecast_hres.csv')
WX=WX.merge(W6[['year','area_id','sh','temp']],on=['year','area_id','sh']).merge(FC,on=['year','area_id','sh'],how='left')
WX['surprise']=WX.rain-WX.fc_rain
base['yr']=base.year.astype(str); base['ry']=base.region+base.yr
def demean(df,cols,fes,it=300):
    D=df[cols].astype(float).copy()
    for _ in range(it):
        old=D.values.copy()
        for f in fes: D=D-D.groupby(df[f]).transform('mean')
        if np.abs(D.values-old).max()<1e-9: break
    return D
def fe_reg(df,y,xs,fes):
    df=df.dropna(subset=[y]+xs); df=df[df.groupby('area_id').year.transform('count')>1]
    D=demean(df,[y]+xs,list(fes))
    return sm.OLS(D[y],D[xs]).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.region)[0]})
MODELS={'A1 осадки 08–20 + утро 06–08':(['rain','rain_early','temp'],None),
        'A2 осадки 06–20':(['rain_06_20','temp'],None),
        'A3 только утро 06–08':(['rain_early','temp'],None),
        'B1 облачность':(['cloud','temp'],None),
        'B2 осадки + облачность':(['rain','cloud','temp'],None),
        'C0 осадки (те же 3 выборов)':(['rain','temp'],[2016,2018,2021]),
        'C1 прогноз накануне':(['fc_rain','temp'],[2016,2018,2021]),
        'C2 прогноз + факт':(['fc_rain','rain','temp'],[2016,2018,2021]),
        'C3 прогноз + «сюрприз» (факт − прогноз)':(['fc_rain','surprise','temp'],[2016,2018,2021])}
FES={'район':('area_id',),'район + год':('area_id','yr'),'район + регион×год':('area_id','ry')}
res=[]
for fn,fes in FES.items():
    for lab,sh in [('настоящая',0),('плацебо −7',-7),('плацебо +7',7)]:
        d=base.merge(WX[WX.sh==sh],on=['year','area_id'])
        for mn,(xs,yrs) in MODELS.items():
            dd=d if yrs is None else d[d.year.isin(yrs)]
            r=fe_reg(dd,'turnout',xs,fes)
            for x in xs:
                if x=='temp': continue
                res.append((mn,fn,lab,x,r.params[x],r.bse[x],r.pvalues[x],int(r.nobs)))
T=pd.DataFrame(res,columns=['модель','ФЭ','погода','переменная','β','se','p','n'])
os.makedirs('weather',exist_ok=True); T.round(5).to_csv('weather/extensions_v1.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_rows',300)
print(T[T['ФЭ']=='район + регион×год'].round(3).to_string())
print(T[(T['ФЭ']=='район + год')&(T['погода']=='настоящая')].round(3).to_string())
d0=base.merge(WX[WX.sh==0],on=['year','area_id']); print('corr fc vs rain', d0[d0.year.isin([2016,2018,2021])].groupby('year').apply(lambda g: round(g.fc_rain.corr(g.rain),2)).to_dict())
print('SD cloud',d0.cloud.std().round(3))

# ── cell 31 · run_jf7fp3pzc69ptq0why6ysjej0y · succeeded ────────────────────────────────────────────
print(T[(T['ФЭ']=='район + год')&(T['погода']!='настоящая')&T['модель'].str[:2].isin(['A1','A2','A3','B1','C1'])].round(3).to_string())

