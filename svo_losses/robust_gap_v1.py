"""Проверка устойчивости: разрыв между официальным и скорректированным по Шпилькину ростом доли ЕР 2021->26
в зависимости от потерь. Варианты опорной явки t0, порогов, спецификаций; перестановочный тест внутри регионов;
поправка Холма и Бенджамини-Хохберга на множественные сравнения.
Запуск: python robust_gap_v1.py <папка v2> <папка data/>; пишет robust_gap_v1.csv, perm_gap_v1.csv, multiple_testing_v1.csv.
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

from statsmodels.stats.multitest import multipletests
UU = UU[UU.voters_registered > 0].copy(); UU['t'] = UU.b / UU.voters_registered; UU['e'] = UU.er_votes / UU.b
UU = UU[UU.b > 0]
def t0_lowER(q):
    def f(g):
        e = wq(g.e, g.voters_registered, q); s_ = g[g.e <= e]; return wq(s_.t, s_.voters_registered, 0.5)
    return f
def t0_median(g): return wq(g.t, g.voters_registered, 0.5)
def t0_mode(g):
    h = np.histogram(g.t.clip(0, 1), bins=100, range=(0, 1), weights=g.voters_registered)[0]
    h = np.convolve(h, np.ones(3) / 3, 'same'); return (np.argmax(h) + 0.5) / 100
T0 = {'ЕР ≤ p10 региона': t0_lowER(0.10), 'ЕР ≤ p25 региона (основная)': t0_lowER(0.25), 'ЕР ≤ p50 региона': t0_lowER(0.50),
      'медиана явки региона': t0_median, 'мода явки региона': t0_mode}
def gap_vars(t0fun, level='region', ercap=None):
    key = ['year', 'region'] if level == 'region' else ['year', 'region', 'tik']
    t0 = UU.groupby(key).apply(t0fun).rename('t0')
    X = UU.join(t0, on=key)
    exc = np.clip(X.b - X.t0 * X.voters_registered, 0, None)
    erc = np.clip(X.er_votes - exc, 0, None); bc = X.b - np.minimum(exc, X.er_votes)
    g = pd.DataFrame({'area_id': X.area_id, 'year': X.year, 'b': X.b, 'er': X.er_votes, 'bc': bc, 'erc': erc}).groupby(['area_id', 'year']).sum()
    g['gap'] = 100 * (g.er / g.b - g.erc / g.bc); g['exc'] = 100 * (1 - g.bc / g.b); w = g[['gap', 'exc']].unstack()
    out = pd.DataFrame(index=d.area_id)
    for a, b in ((2016, 2021), (2021, 2026)):
        p = f'{a%100}{b%100}'
        out['gap_' + p] = d.area_id.map(w[('gap', b)]).values - d.area_id.map(w[('gap', a)]).values
        out['exc_' + p] = d.area_id.map(w[('exc', b)]).values - d.area_id.map(w[('exc', a)]).values
    return out
def est(y, data, x='x', ctrl='+urban_share+lpop', w=True):
    data = data.dropna(subset=[y, x]); f = f'{y} ~ {x} + C(region){ctrl}'
    m = (smf.wls(f, data, weights=data.w) if w else smf.ols(f, data)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(data.region)[0]})
    return m.params[x] * data[x].std(), m.bse[x] * data[x].std(), m.pvalues[x], int(m.nobs)
rows = []
base = None
for name, fn in T0.items():
    for level in ('region', 'tik'):
        G = gap_vars(fn, level); dd = d.copy()
        for c in G.columns: dd[c] = G[c].values
        for y in ('gap_2126', 'gap_1621', 'exc_2126', 'exc_1621'):
            rows.append(('t0', f'{name}; уровень {"региона" if level=="region" else "ТИК"}', y, *est(y, dd)))
        if name.endswith('(основная)') and level == 'region': base = dd
# спецификации на основной t0
dd = base.copy()
dd['logx'] = np.log1p(dd.x); dd['x_v'] = dd.deaths_pre2026_per1000_voters2021; dd['x24'] = dd.deaths_pre2024pres / dd.adults2020 * 1000
dd['rank_x'] = dd.groupby('region').x.rank(pct=True)
specs = [('без весов', dict(w=False)), ('без контролей', dict(ctrl='')), ('контроль явки и ЕР 2021', dict(ctrl='+urban_share+lpop+turnout_2021+er_share_2021')),
         ('log(1+потери)', dict(x='logx')), ('на 1000 избирателей 2021', dict(x='x_v')), ('погибшие до 17.03.2024', dict(x='x24')),
         ('ранг потерь внутри региона', dict(x='rank_x'))]
for nm, kw in specs:
    for y in ('gap_2126', 'gap_1621'): rows.append(('спецификация', nm, y, *est(y, dd, **kw)))
q99 = dd.x.quantile(0.99)
for nm, sub in [('без верхнего 1% потерь', dd[dd.x <= q99]), ('без республик Северного Кавказа и Тывы', dd[~dd.region.str.contains('Дагестан|Чечен|Ингуш|Кабардино|Карачаево|Северная Осетия|Тыва')]),
                ('без районов с аномальными УИК 2021', dd[dd.anom21 == 0]), ('только районы с аномальными УИК 2021', dd[dd.anom21 > 0])]:
    for y in ('gap_2126', 'gap_1621'): rows.append(('выборка', nm, y, *est(y, sub)))
R = pd.DataFrame(rows, columns=['группа', 'вариант', 'y', 'b_per_sd', 'se_per_sd', 'p', 'n'])
R.to_csv(V2 + 'robust_gap_v1.csv', index=False)
# перестановочный тест внутри регионов (основная t0, основная спецификация, без кластеров: сравниваем коэффициент)
rng = np.random.default_rng(42)
D = dd.dropna(subset=['gap_2126', 'gap_1621']).copy()
def coef(y, xcol):
    m = smf.wls(f'{y} ~ {xcol} + C(region)+urban_share+lpop', D, weights=D.w).fit(); return m.params[xcol]
obs = {y: coef(y, 'x') for y in ('gap_2126', 'gap_1621')}
perm = {y: [] for y in obs}
for i in range(1000):
    D['xp'] = D.groupby('region').x.transform(lambda s: rng.permutation(s.values))
    for y in obs: perm[y].append(coef(y, 'xp'))
P = pd.DataFrame({'y': list(obs), 'b_obs': list(obs.values()),
                  'p_perm_two_sided': [np.mean(np.abs(perm[y]) >= abs(obs[y])) for y in obs]})
P.to_csv(V2 + 'perm_gap_v1.csv', index=False)
# множественные сравнения: все оценки на 2021->26 из estimates_v1, estimates_clean_v1 и основной разрыв
E1 = pd.read_csv(V2 + 'estimates_v1.csv'); E2 = pd.read_csv(V2 + 'estimates_clean_v1.csv')
M = pd.concat([E1[['spec', 'y', 'p']].rename(columns={'spec': 'источник'}), E2[['sample', 'y', 'p']].rename(columns={'sample': 'источник'})])
M = M[M.y.str.contains('2126')].reset_index(drop=True)
M['p_holm'] = multipletests(M.p, method='holm')[1]; M['q_bh'] = multipletests(M.p, method='fdr_bh')[1]
M.to_csv(V2 + 'multiple_testing_v1.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(R.round(3).to_string()); print(P.round(4).to_string()); print('оценок 2021->26:', len(M)); print(M.sort_values('p').head(6).round(3).to_string())
