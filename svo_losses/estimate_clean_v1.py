"""Оценки без вбросов: фильтры УИК (>80/80, <=70/70) и коррекция Шпилькина (опорная явка t0 = взвешенная медиана
явки УИК с долей ЕР не выше 25-го перцентиля региона; бюллетени сверх t0 считаются вброшенными за ЕР; выбор t0 мой).
Запуск: python estimate_clean_v1.py <папка v2> <папка data/>; пишет estimates_clean_v1.csv.
"""
import pandas as pd, numpy as np, zipfile, sys, statsmodels.formula.api as smf
V2, DATA = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'
A = pd.read_csv(V2 + 'svo_areas_2016_2026.csv')
d = A[A.in_all_years & A.adults2020.gt(0) & ~A.federal_city].copy()
d['x'] = d.deaths_pre2026_per1000_adults
for a, b in ((2016, 2021), (2021, 2026)):
    s = f'{a%100}{b%100}'
    d['dT_' + s] = 100 * (d[f'turnout_{b}'] - d[f'turnout_{a}']); d['dE_' + s] = 100 * (d[f'er_share_{b}'] - d[f'er_share_{a}'])
d['lpop'] = np.log(d.adults2020); d['w'] = d.voters_2021
for k in 'TE': d['dd' + k] = d[f'd{k}_2126'] - d[f'd{k}_1621']
# участки: аномальные (явка > 80% и ЕР > 80%) и «чистые»
full = pd.read_csv(DATA + 'elections_uik_2011_2021.csv.gz', low_memory=False)
z = pd.read_csv(zipfile.ZipFile(DATA + 'raw/2026.csv.zip').open('2026.csv'))
z = z.rename(columns={[c for c in z.columns if 'ЕДИНАЯ РОССИЯ' in c][0]: 'er_votes', 'registered': 'voters_registered'}); z['year'] = 2026
cols = ['year', 'region', 'tik', 'voters_registered', 'er_votes', 'valid', 'invalid']
UU = pd.concat([full[full.year.isin([2016, 2021]) & (full.is_deg != True)][cols], z[z.region != 'Иностранные участки'][cols]])
UU = UU.merge(pd.read_csv(V2 + 'tik_crosswalk_2016_2026.csv')[['year', 'region', 'tik', 'unit_id']], on=['year', 'region', 'tik'], how='left') \
       .merge(pd.read_csv(V2 + 'svo_unit_to_area.csv'), on='unit_id', how='left')
UU['b'] = UU.valid + UU.invalid; UU['anom'] = (UU.b / UU.voters_registered > 0.8) & (UU.er_votes / UU.b > 0.8)
g21 = UU[UU.year == 2021]
d['anom21'] = d.area_id.map((g21.anom * g21.voters_registered).groupby(g21.area_id).sum() / g21.groupby('area_id').voters_registered.sum())
cl = UU[~UU.anom].groupby(['area_id', 'year'])[['voters_registered', 'b', 'er_votes']].sum()
cl['t'] = cl.b / cl.voters_registered; cl['e'] = cl.er_votes / cl.b; cw = cl[['t', 'e']].unstack()
for a, b in ((2016, 2021), (2021, 2026)):
    s = f'{a%100}{b%100}'
    d['cT_' + s] = 100 * (d.area_id.map(cw[('t', b)]) - d.area_id.map(cw[('t', a)])); d['cE_' + s] = 100 * (d.area_id.map(cw[('e', b)]) - d.area_id.map(cw[('e', a)]))

UU = UU[UU.voters_registered > 0].copy(); UU['t'] = UU.b / UU.voters_registered; UU['e'] = UU.er_votes / UU.b
def wq(x, w, q):
    o = np.argsort(x.values); c = np.cumsum(w.values[o]); return x.values[o][np.searchsorted(c, q * c[-1])]
t0 = {}
for (y, r), g in UU.groupby(['year', 'region']):
    g = g[g.b > 0]; e25 = wq(g.e, g.voters_registered, 0.25); s_ = g[g.e <= e25]; t0[(y, r)] = wq(s_.t, s_.voters_registered, 0.5)
UU['t0'] = [t0.get(k, np.nan) for k in zip(UU.year, UU.region)]
exc = np.clip(UU.b - UU.t0 * UU.voters_registered, 0, None)
UU['er_c'] = np.clip(UU.er_votes - exc, 0, None); UU['b_c'] = UU.b - np.minimum(exc, UU.er_votes)
def area_out(mask, tag, bcol='b', ecol='er_votes'):
    g = UU[mask].groupby(['area_id', 'year']).agg(v=('voters_registered', 'sum'), b=(bcol, 'sum'), er=(ecol, 'sum'))
    g['t'] = g.b / g.v; g['e'] = g.er / g.b; w = g[['t', 'e']].unstack()
    for a, b in ((2016, 2021), (2021, 2026)):
        s_ = f'{a%100}{b%100}'
        d[f'{tag}T_{s_}'] = 100 * (d.area_id.map(w[('t', b)]) - d.area_id.map(w[('t', a)])); d[f'{tag}E_{s_}'] = 100 * (d.area_id.map(w[('e', b)]) - d.area_id.map(w[('e', a)]))
area_out(UU.b >= 0, 'all'); area_out(~((UU.t > 0.8) & (UU.e > 0.8)), 'c80'); area_out((UU.t <= 0.7) & (UU.e <= 0.7), 'c70')
area_out(UU.b >= 0, 'sh', 'b_c', 'er_c')
for p in ('2126', '1621'): d['gapE_' + p] = d['allE_' + p] - d['shE_' + p]
sd = d.x.std(); rows = []
for tag, name in [('all', 'все участки'), ('c80', 'без УИК с явкой и ЕР > 80%'), ('c70', 'только УИК с явкой и ЕР <= 70%'), ('sh', 'коррекция Шпилькина'), ('gap', 'официальная минус скорректированная')]:
    for y in (['E_2126', 'E_1621', 'T_2126', 'T_1621'] if tag != 'gap' else ['E_2126', 'E_1621']):
        dd = d.dropna(subset=[tag + y])
        m = smf.wls(f'{tag+y} ~ x + C(region)+urban_share+lpop', dd, weights=dd.w).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd.region)[0]})
        rows.append((name, y, m.params['x'], m.bse['x'], m.pvalues['x'], int(m.nobs)))
R = pd.DataFrame(rows, columns=['sample', 'y', 'b', 'se', 'p', 'n'])
R['b_per_sd'] = R.b * sd; R['ci95_per_sd_lo'] = (R.b - 1.96 * R.se) * sd; R['ci95_per_sd_hi'] = (R.b + 1.96 * R.se) * sd
R.to_csv(V2 + 'estimates_clean_v1.csv', index=False)
print('лишние бюллетени по Шпилькину, %:', UU.groupby('year').apply(lambda g: 100 * (g.b - g.b_c).sum() / g.b.sum()).round(1).to_dict())
pd.set_option('display.width', 220); print(R.round(3).to_string())
