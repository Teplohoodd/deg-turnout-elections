"""Проверки: контроли (город/село, размер, прошлый уровень и тренд), ступени интенсивности, прифронтовые районы.
Запуск: python estimate_robust.py <out>"""
import sys, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
OUT = sys.argv[1]
P = pd.read_csv(f'{OUT}/panel_strikes_6elections.csv'); P = P[P.in_all_years & P.pop2020.notna()]
FRONT = ['Белгородская область', 'Курская область', 'Брянская область', 'Республика Крым', 'город Севастополь']
A = P.drop_duplicates('area_id').set_index('area_id').copy()
for v in ['turnout', 'inc_share', 'inc_abs', 'voters']:
    w = P.pivot(index='area_id', columns='year', values=v)
    for y in w.columns: A[f'{v}_{y}'] = w[y]
A['front'] = A.region.isin(FRONT); A['lpop'] = np.log(A.pop2020); A['urban'] = A.urban_share.fillna(0)
A['bin26'] = pd.cut(A.hit_26, [-1, 0, 4, 49, 499, 1e9], labels=['0', '1-4', '5-49', '50-499', '500+'])
A['bin24'] = pd.cut(A.hit_24, [-1, 0, 4, 49, 499, 1e9], labels=['0', '1-4', '5-49', '50-499', '500+'])
for tag in ['24', '26']:
    A[f'any{tag}'] = (A[f'hit_{tag}'] > 0) * 1.0; A[f'log{tag}'] = np.log1p(A[f'hit_{tag}']); A[f'cas{tag}'] = (A[f'cas_{tag}'] > 0) * 1.0
A['dvoters_2126'] = (np.log(A.voters_2026) - np.log(A.voters_2021)) * 100
A['dvoters_1621'] = (np.log(A.voters_2021) - np.log(A.voters_2016)) * 100
A = A.reset_index()
rows = []
def run(name, d, dep, x, ctr, cluster=True, extra=''):
    f = f'{dep} ~ {x} + C(region)' + (' + ' + ' + '.join(ctr) if ctr else '')
    d = d.dropna(subset=[c for c in ['turnout_2011'] if 'turnout_2011' in f])
    m = smf.ols(f, d).fit()
    m = m.get_robustcov_results('cluster', groups=pd.factorize(d.loc[m.model.data.row_labels, 'region'])[0]) if cluster else m.get_robustcov_results('HC1')
    for k, n in enumerate(m.model.exog_names):
        if n.startswith(x.split('(')[-1].split(')')[0]) or n == x or (x.startswith('C(') and x[2:-1] in n):
            rows.append(dict(spec=name, dep=dep, term=n, b=m.params[k], se=m.bse[k], p=m.pvalues[k], n=int(m.nobs), controls=', '.join(ctr) or 'нет', se_type='кластер по региону' if cluster else 'HC1'))
OUTS = ['turnout', 'inc_share', 'inc_abs']
for sname, d in [('все', A), ('без прифронтовых', A[~A.front])]:
    for y in OUTS:
        A[f'd26_{y}'] = A[f'{y}_2026'] - A[f'{y}_2021']; A[f'd21_{y}'] = A[f'{y}_2021'] - A[f'{y}_2016']
        A[f'd24_{y}'] = A[f'{y}_2024'] - A[f'{y}_2018']; A[f'd16_{y}'] = A[f'{y}_2016'] - A[f'{y}_2011']
    d = A if sname == 'все' else A[~A.front]
    for y in OUTS:
        for x in ['any26', 'log26', 'cas26']:
            run(f'{sname}: 2021→2026', d, f'd26_{y}', x, [])
            run(f'{sname}: 2021→2026', d, f'd26_{y}', x, ['urban', 'lpop'])
            run(f'{sname}: 2021→2026', d, f'd26_{y}', x, ['urban', 'lpop', f'{y}_2021', f'd21_{y}'])
            run(f'{sname}: плацебо 2016→2021', d, f'd21_{y}', x, [])
            run(f'{sname}: плацебо 2016→2021', d, f'd21_{y}', x, ['urban', 'lpop'])
            run(f'{sname}: плацебо 2016→2021', d, f'd21_{y}', x, ['urban', 'lpop', f'{y}_2016', f'd16_{y}'])
        for x in ['any24', 'log24']:
            run(f'{sname}: 2018→2024', d, f'd24_{y}', x, [])
            run(f'{sname}: 2018→2024', d, f'd24_{y}', x, ['urban', 'lpop', f'{y}_2018'])
        run(f'{sname}: ступени 2021→2026', d, f'd26_{y}', 'C(bin26)', ['urban', 'lpop'])
        run(f'{sname}: ступени, плацебо 2016→2021', d, f'd21_{y}', 'C(bin26)', ['urban', 'lpop'])
    run(f'{sname}: список избирателей 2021→2026, %', d, 'dvoters_2126', 'C(bin26)', ['urban', 'lpop'])
    run(f'{sname}: список избирателей 2016→2021, % (плацебо)', d, 'dvoters_1621', 'C(bin26)', ['urban', 'lpop'])
F = A[A.region.isin(['Белгородская область', 'Курская область', 'Брянская область'])]
for y in OUTS + ['dvoters']:
    dep26 = f'd26_{y}' if y != 'dvoters' else 'dvoters_2126'; dep21 = f'd21_{y}' if y != 'dvoters' else 'dvoters_1621'
    run('Белгород+Курск+Брянск: 2021→2026', F, dep26, 'log26', ['urban', 'lpop'], cluster=False)
    run('Белгород+Курск+Брянск: плацебо 2016→2021', F, dep21, 'log26', ['urban', 'lpop'], cluster=False)
    if y != 'dvoters': run('Белгород+Курск+Брянск: 2018→2024', F, f'd24_{y}', 'log24', ['urban', 'lpop'], cluster=False)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/estimates_robust.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 600); pd.set_option('display.max_colwidth', 60)
print(R.assign(b=R.b.round(2), se=R.se.round(2), p=R.p.round(3)).to_string())
print(A.groupby('bin26').agg(n=('area_id', 'size'), urban=('urban', 'mean'), pop=('pop2020', 'median'), front=('front', 'mean')))
print(F.groupby('bin26')[['d26_turnout', 'd21_turnout', 'd26_inc_share', 'd21_inc_share', 'dvoters_2126', 'dvoters_1621']].mean().round(2), F.bin26.value_counts())
