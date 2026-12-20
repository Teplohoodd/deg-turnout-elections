"""События карты «Новой газеты Европа» и UCDP GED -> районы (area_id из svo_losses) -> панель 6 выборов.
Запуск: python build_strikes.py <raw> <ext> <project-files> <out>
  raw: ng_full_data.json, GEDEvent_v26_1.csv, GEDEvent_v26_01_26_09.csv
  ext: settlements.csv, new-settlements.csv (зеркало ИНИД github.com/NickyX3/russia_settlements)"""
import sys, re
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

RAW, EXT, PF, OUT = sys.argv[1:5]
FED = {'москва', 'санкт-петербург', 'севастополь'}
E24, E26 = pd.Timestamp('2024-03-15'), pd.Timestamp('2026-09-18')   # первые дни голосования

def rnorm(x):
    x = x.lower().replace('ё', 'е'); x = re.sub(r'\s*\(.*?\)', '', x); x = re.sub(r'\s*-\s*', '-', x)
    x = x.replace('город ', '').replace('-кузбасс', '').replace('-чувашия', '').replace(
        'республика карачаево-черкесия', 'карачаево-черкесская республика')
    return x.strip()

def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6371.0

# --- населённые пункты ИНИД -> район
s = pd.concat([pd.read_csv(f'{EXT}/{f}', sep=';', dtype={'oktmo': str}) for f in ['settlements.csv', 'new-settlements.csv']]).drop_duplicates('id')
s['rk'] = s.region.map(rnorm)
s['mkey'] = np.where(s.rk.isin(FED), 'fed|' + s.rk, s.rk + '|' + s.municipality.fillna('').str.lower().str.replace('ё', 'е'))
L = pd.read_csv(f'{PF}/analysis_svo/v2/svo_tik_municipality_links.csv')
U2A = pd.read_csv(f'{PF}/analysis_svo/v2/svo_unit_to_area.csv').set_index('unit_id').area_id
m2a = L.dropna(subset=['mkey']).assign(a=lambda d: d.unit_id.map(U2A)).dropna(subset=['a']).groupby('mkey').a.first()
A = pd.read_csv(f'{PF}/analysis_svo/v2/svo_areas_2016_2026.csv')
for _, r in A[A.federal_city].iterrows(): m2a['fed|' + rnorm(r.region)] = r.area_id
s['area_id'] = s.mkey.map(m2a)
s = s.dropna(subset=['latitude_dd', 'longitude_dd']).reset_index(drop=True)
tree = cKDTree(xyz(s.latitude_dd.values, s.longitude_dd.values))

def to_area(lat, lon):
    d, i = tree.query(xyz(lat, lon))
    return s.area_id.values[i], d, s.rk.values[i], s.population.values[i], s.settlement.values[i]

# --- Новая газета Европа
g = pd.read_json(f'{RAW}/ng_full_data.json')
g['date'] = pd.to_datetime(g.created_at).dt.tz_localize(None)
g['area_id'], g['d_settl_km'], g['rk_settl'], g['pop_settl'], g['settl'] = to_area(g.latitude.values, g.longitude.values)
# Точность привязки — по адресу, который вернул геокодер (fetch_addresses.py):
#   region   — только регион («Курская обл., Россия»: «над областью сбито…»); к району отнести нельзя;
#   district — район или округ («Миллеровский р-н, …»); точка — центр района, район определяется верно;
#   place    — населённый пункт, улица, объект.
ad = pd.read_csv(f'{RAW}/ng_point_addresses.csv')[['latitude', 'longitude', 'google_address']]
g = g.merge(ad, on=['latitude', 'longitude'], how='left')
first = g.google_address.fillna('').str.split(',').str[0].str.strip()
npart = g.google_address.fillna('').str.count(',') + 1
REGW = r'(?:обл\.|область|край|Респ\.|Республика|автономный округ|АО)'
is_reg = (first.str.contains(REGW) & (npart <= 2)) | g.google_address.isin(['Крым', 'Крымский полуостров', 'Россия', 'Республика Крым']) | g.google_address.isna()
is_dist = first.str.contains(r'р-н|район|округ') & ~is_reg
g['geo_prec'] = np.where(is_reg, 'region', np.where(is_dist, 'district', 'place'))
g['region_level'] = g.geo_prec == 'region'
SHORT = {'Атака БПЛА': 'uav', 'Перехват/сбитие БПЛА или ракеты': 'intercept', 'Ракетный удар, артиллерия': 'shell',
         'Военно-морская атака': 'naval', 'Наземное наступление, штурм, уличные бои': 'ground', 'Пилотируемый воздушный удар': 'air'}
g['cat'] = g.category.map(SHORT)
for c in ['has_casualties', 'has_destruction']: g[c] = g[c].fillna(0).astype(bool)
g.drop(columns=['created_at']).to_csv(f'{OUT}/ng_events_areas.csv.gz', index=False)

# --- UCDP (только события с погибшими)
u = pd.concat([pd.read_csv(f'{RAW}/{f}', low_memory=False) for f in ['GEDEvent_v26_1.csv', 'GEDEvent_v26_01_26_09.csv']])
u = u[u.country.str.contains('Russia') & (u.year >= 2022) & u.dyad_name.str.contains('Ukraine', na=False)].copy()
u['date'] = pd.to_datetime(u.date_start)
u['area_id'], u['d_settl_km'], *_ = to_area(u.latitude.values, u.longitude.values)
u['precise'] = u.where_prec <= 3          # точка, окрестность или район (adm2)
u[['id', 'date', 'adm_1', 'adm_2', 'where_prec', 'latitude', 'longitude', 'best', 'deaths_civilians', 'area_id', 'precise']].to_csv(f'{OUT}/ucdp_events_areas.csv', index=False)

# --- воздействие по районам
ok = g[~g.region_level & g.area_id.notna()]
def cnt(d, name): return d.groupby('area_id').size().rename(name)
X = pd.DataFrame(index=A.area_id)
for tag, cut in [('24', E24), ('26', E26)]:
    p = ok[ok.date < cut]
    X = X.join(cnt(p, f'ev_{tag}'))
    X = X.join(cnt(p[p.cat.isin(['uav', 'shell', 'air', 'naval', 'ground'])], f'hit_{tag}'))     # без перехватов
    X = X.join(cnt(p[p.cat == 'uav'], f'uav_{tag}')).join(cnt(p[p.cat == 'shell'], f'shell_{tag}'))
    X = X.join(cnt(p[p.cat == 'intercept'], f'intercept_{tag}'))
    X = X.join(cnt(p[p.has_casualties], f'cas_{tag}')).join(cnt(p[p.has_destruction], f'destr_{tag}'))
    q = u[u.precise & u.area_id.notna() & (u.date < cut)]
    X = X.join(cnt(q, f'ucdp_{tag}')).join(q.groupby('area_id').best.sum().rename(f'ucdp_deaths_{tag}'))
X = X.join(cnt(ok[(ok.date >= E26 - pd.Timedelta(days=365)) & (ok.date < E26)], 'ev_last12m'))
X = X.join(cnt(ok[(ok.date >= E24) & (ok.date < E26)], 'ev_24_26'))
X = X.fillna(0).astype(int).reset_index()
X = X.merge(A[['area_id', 'region', 'pop2020', 'adults2020', 'urban_share', 'lat', 'lon', 'voters_2021', 'in_all_years',
               'deaths_pre2026_per1000_adults']], on='area_id')
# расстояние до ближайшего «точного» события до выборов 2026 и до границы подконтрольной Украине территории (грубо: до точек UCDP на Украине нет — берём расстояние до ближайшего удара)
t2 = cKDTree(xyz(ok[ok.date < E26].latitude.values, ok[ok.date < E26].longitude.values))
X['dist_event_km'] = t2.query(xyz(X.lat.fillna(0).values, X.lon.fillna(0).values))[0]
X.loc[X.lat.isna(), 'dist_event_km'] = np.nan
X.to_csv(f'{OUT}/strikes_areas.csv', index=False)

# --- панель 6 выборов
P = pd.read_csv(f'{PF}/analysis_weather/area_lines6.csv')[['year', 'area_id', 'region', 'voters', 'ballots', 'inc']]
P['turnout'] = P.ballots / P.voters * 100; P['inc_share'] = P.inc / P.ballots * 100; P['inc_abs'] = P.inc / P.voters * 100
P = P.merge(X.drop(columns=['region']), on='area_id')
P.to_csv(f'{OUT}/panel_strikes_6elections.csv', index=False)

# --- отчёт
print('NG events', len(g), '| region-level', int(g.region_level.sum()), '| no area', int((g.area_id.isna() & ~g.region_level).sum()), '| usable', len(ok))
print(g.groupby(['geo_prec', 'cat']).size().unstack(0).fillna(0).astype(int))
print(g[g.region_level].google_address.value_counts().head(12).to_dict())
print('no-area by region:', g[g.area_id.isna() & ~g.region_level].region.value_counts().head(12).to_dict())
print('dist to settlement km: median %.1f, p95 %.1f' % (ok.d_settl_km.median(), ok.d_settl_km.quantile(.95)))
gg = ok.assign(same=ok.rk_settl == ok.region.map(rnorm)); print('region of nearest settlement == NG region:', gg.same.mean())
print('UCDP events', len(u), 'precise', int(u.precise.sum()))
Z = X[X.in_all_years]
print('areas', len(Z), '| any event before 2026:', (Z.ev_26 > 0).sum(), '| any hit:', (Z.hit_26 > 0).sum(), '| before 2024:', (Z.ev_24 > 0).sum(), '| ucdp:', (Z.ucdp_26 > 0).sum())
print('regions with >=1 hit area and >=1 non-hit area:', Z.groupby('region').hit_26.agg(lambda x: (x > 0).any() and (x == 0).any()).sum())
print(Z.hit_26.describe(percentiles=[.5, .75, .9, .95, .99]))
print(Z.sort_values('hit_26', ascending=False)[['area_id', 'region', 'hit_26', 'ev_26', 'ucdp_26', 'pop2020']].head(20))
