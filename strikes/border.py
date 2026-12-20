"""Приграничье (Белгородская, Курская, Брянская области): интенсивность ударов и явка. Проверки и рисунки.
Запуск: python border.py <out>"""
import sys, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
OUT = sys.argv[1]
P = pd.read_csv(f'{OUT}/panel_strikes_6elections.csv'); P = P[P.in_all_years & P.pop2020.notna()]
B3 = ['Белгородская область', 'Курская область', 'Брянская область']
A = P.drop_duplicates('area_id').set_index('area_id').copy()
for v in ['turnout', 'inc_share', 'inc_abs', 'voters']:
    w = P.pivot(index='area_id', columns='year', values=v)
    for y in w.columns: A[f'{v}_{y}'] = w[y]
A['lpop'] = np.log(A.pop2020); A['urban'] = A.urban_share.fillna(0)
A['log26'] = np.log1p(A.hit_26); A['log24'] = np.log1p(A.hit_24); A['logucdp'] = np.log1p(A.ucdp_26); A['logcas'] = np.log1p(A.cas_26)
A['logpc'] = np.log1p(A.hit_26 / A.pop2020 * 1e3)
for y in ['turnout', 'inc_share', 'inc_abs']:
    A[f'd26_{y}'] = A[f'{y}_2026'] - A[f'{y}_2021']; A[f'd21_{y}'] = A[f'{y}_2021'] - A[f'{y}_2016']; A[f'd2426_{y}'] = A[f'{y}_2026'] - A[f'{y}_2024']
A['dvot26'] = (np.log(A.voters_2026) - np.log(A.voters_2021)) * 100
F = A[A.region.isin(B3)].reset_index()
OCC = F.turnout_2026 < 30      # Суджанский и Глушковский районы: бои на территории, жители эвакуированы
rows = []
def run(name, d, dep, x, ctr='urban + lpop'):
    m = smf.ols(f'{dep} ~ {x} + C(region) + {ctr}', d).fit(cov_type='HC1')
    rows.append(dict(spec=name, dep=dep, exposure=x, b=m.params[x], se=m.bse[x], p=m.pvalues[x], n=int(m.nobs)))
for dep in ['d26_turnout', 'd21_turnout', 'd26_inc_share', 'd21_inc_share', 'd26_inc_abs', 'd21_inc_abs', 'dvot26']:
    run('основная', F, dep, 'log26')
    run('без Суджанского и Глушковского районов', F[~OCC], dep, 'log26')
    run('без районов с 500+ ударами', F[F.hit_26 < 500], dep, 'log26')
    run('удары на 1000 жителей (лог)', F, dep, 'logpc')
    run('только удары с пострадавшими (лог)', F, dep, 'logcas')
    run('UCDP: события с погибшими (лог)', F, dep, 'logucdp')
    run('с контролем уровня и тренда', F, dep, 'log26', 'urban + lpop + turnout_2021 + inc_share_2021' + (' + d21_turnout' if dep.startswith('d26') else ''))
    for r in B3: run(f'только {r}', F[F.region == r], dep, 'log26', 'urban + lpop') if False else None
    for r in B3:
        d = F[F.region == r]; m = smf.ols(f'{dep} ~ log26 + urban + lpop', d).fit(cov_type='HC1')
        rows.append(dict(spec=f'только {r}', dep=dep, exposure='log26', b=m.params['log26'], se=m.bse['log26'], p=m.pvalues['log26'], n=int(m.nobs)))
# перестановочный тест: перемешиваю интенсивность между районами внутри области
rng = np.random.default_rng(1)
def stat(d, dep, x='log26'): return smf.ols(f'{dep} ~ {x} + C(region) + urban + lpop', d).fit().params[x]
for dep in ['d26_turnout', 'd21_turnout', 'd26_inc_share']:
    b0 = stat(F, dep); bs = []
    for _ in range(2000):
        d = F.copy(); d['log26'] = d.groupby('region').log26.transform(lambda s: rng.permutation(s.values)); bs.append(stat(d, dep))
    rows.append(dict(spec='перестановочный тест (2000)', dep=dep, exposure='log26', b=b0, se=np.std(bs), p=(np.abs(bs) >= abs(b0)).mean(), n=len(F)))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/estimates_border.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
print(R.assign(b=R.b.round(2), se=R.se.round(2), p=R.p.round(3)).to_string())
F.to_csv(f'{OUT}/border_areas.csv', index=False)

# --- рисунки
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for a, dep, ttl in [(ax[0], 'd21_turnout', 'До ударов: 2016 → 2021 (плацебо)'), (ax[1], 'd26_turnout', 'После ударов: 2021 → 2026')]:
    a.scatter(F.log26, F[dep], s=14, color='0.25')
    k = np.polyfit(F.log26, F[dep], 1); xs = np.array([0, F.log26.max()]); a.plot(xs, np.polyval(k, xs), color='0.25', lw=1)
    a.axhline(0, color='0.8', lw=0.6); a.set_title(ttl, fontsize=10, loc='left')
    a.set_xticks(np.log1p([0, 10, 100, 1000])); a.set_xticklabels(['0', '10', '100', '1000'])
ax[0].set_ylabel('Изменение явки, процентные пункты')
fig.supxlabel('Число ударов по району с 24.02.2022 до 18.09.2026 (логарифмическая шкала)', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_border_turnout.png', dpi=200)

g = pd.read_csv(f'{OUT}/ng_events_areas.csv.gz', parse_dates=['date']); g = g[g.cat != 'intercept']
g['m'] = g.date.dt.to_period('M').dt.to_timestamp()
g['zone'] = np.where(g.region.isin(['Белгородская область', 'Курская область', 'Брянская область']), 'Белгородская, Курская, Брянская области',
                     np.where(g.region == 'Крым и Севастополь', 'Крым и Севастополь', 'Остальные регионы'))
t = g[g.m < '2026-12-01'].groupby(['m', 'zone']).size().unstack(fill_value=0)
fig, a = plt.subplots(figsize=(8, 3.6))
for c, ls in zip(t.columns, ['-', ':', '--']): a.plot(t.index, t[c], color='0.2', ls=ls, lw=1.2, label=c)
for d, lab in [('2024-03-15', 'президентские\nвыборы 2024'), ('2026-09-18', 'выборы в\nГосдуму 2026')]:
    a.axvline(pd.Timestamp(d), color='0.7', lw=0.8); a.text(pd.Timestamp(d) - pd.Timedelta(days=8), t.values.max() * 0.72, lab, fontsize=8, ha='right', va='top')
a.set_ylabel('Число ударов в месяц (без перехватов)'); a.set_xlabel('Месяц'); a.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_events_by_month.png', dpi=200)
