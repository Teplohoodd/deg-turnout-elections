"""Первые оценки: потери на СВО (до выборов 20.09.2026, на 1000 взрослых 2020) -> изменение явки и доли ЕР.
Запуск: python estimate_v1.py <папка v2> <папка data/> ; пишет estimates_v1.csv и estimates_types_v1.csv в <папка v2>.
Выборка: районы с выборами во всех трёх годах, без Москвы, Петербурга, Севастополя. Ошибки кластеризованы по регионам.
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
CTRL = '+urban_share+lpop'
def fit(y, data, ctrl=CTRL, w=True, xs='x'):
    data = data.dropna(subset=[y]); f = f'{y} ~ {xs} + C(region){ctrl}'
    m = (smf.wls(f, data, weights=data.w) if w else smf.ols(f, data)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(data.region)[0]})
    return m
rows = []
sd = d.x.std()
def add(spec, y, data, **kw):
    m = fit(y, data, **kw); rows.append((spec, y, m.params['x'], m.bse['x'], m.pvalues['x'], int(m.nobs)))
for spec, kw in [('FE регионов, веса', dict(ctrl='')), ('FE + контроли, веса', {}), ('FE, без весов', dict(ctrl='', w=False)), ('FE + контроли, без весов', dict(w=False))]:
    for y in ['dT_2126', 'dT_1621', 'dE_2126', 'dE_1621']: add(spec, y, d, **kw)
for y in ['ddT', 'ddE']: add('разность трендов (2126 минус 1621), FE + контроли, веса', y, d)
for y in ['cT_2126', 'cT_1621', 'cE_2126', 'cE_1621']: add('только УИК без аномалий, FE + контроли, веса', y, d)
for y in ['dT_2126', 'dT_1621', 'dE_2126', 'dE_1621']:
    add('районы без аномальных УИК в 2021', y, d[d.anom21 == 0]); add('районы с аномальными УИК в 2021', y, d[d.anom21 > 0])
R = pd.DataFrame(rows, columns=['spec', 'y', 'b', 'se', 'p', 'n'])
R['b_per_sd'] = R.b * sd; R['ci95_per_sd_lo'] = (R.b - 1.96 * R.se) * sd; R['ci95_per_sd_hi'] = (R.b + 1.96 * R.se) * sd
R.to_csv(V2 + 'estimates_v1.csv', index=False)
d['xi'] = d.inmates_pre2026 / d.adults2020 * 1000; d['xm'] = d.mobilized_pre2026 / d.adults2020 * 1000
d['xv'] = d.volunteers_pre2026 / d.adults2020 * 1000; d['xo'] = d.x - d.xi - d.xm - d.xv
T = []
for y in ['dT_2126', 'dT_1621', 'dE_2126', 'dE_1621']:
    m = fit(y, d, xs='xi+xm+xv+xo')
    for k, nm in zip(['xi', 'xm', 'xv', 'xo'], ['заключённые', 'мобилизованные', 'добровольцы', 'прочие и неизвестно']):
        T.append((y, nm, m.params[k], m.bse[k], m.pvalues[k], d[k].mean(), d[k].std()))
pd.DataFrame(T, columns=['y', 'type', 'b', 'se', 'p', 'x_mean', 'x_sd']).to_csv(V2 + 'estimates_types_v1.csv', index=False)
print('районов', len(d), 'регионов', d.region.nunique(), 'x: среднее %.2f, SD %.2f' % (d.x.mean(), sd))
print('доля районов без аномальных УИК в 2021: %.2f' % (d.anom21 == 0).mean())
pd.set_option('display.width', 220); print(R.round(3).to_string()); print(pd.read_csv(V2 + 'estimates_types_v1.csv').round(3).to_string())
