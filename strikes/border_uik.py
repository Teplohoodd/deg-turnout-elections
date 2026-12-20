"""Приграничье на уровне участков: падение явки сосредоточено в немногих участках (отъезд) или размазано по всем (неявка)?
Запуск: python border_uik.py <project-files> <out>"""
import sys, zipfile, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
PF, OUT = sys.argv[1], sys.argv[2]
B3 = ['Белгородская область', 'Курская область', 'Брянская область']
U = pd.read_parquet(f'{PF}/data/elections_uik_2011_2021.parquet')
U = U[(U.year == 2021) & U.region.isin(B3) & (U.is_deg != True)]
a = pd.DataFrame({'region': U.region, 'tik': U.tik, 'num': U.uik_num, 'voters': U.voters_registered, 'ballots': U.valid + U.invalid, 'er': U.er_votes,
                  'outside': U.ballots_outside})
z = pd.read_csv(zipfile.ZipFile(f'{PF}/data/raw/2026.csv.zip').open('2026.csv'), low_memory=False); z = z[z.region.isin(B3)]
b = pd.DataFrame({'region': z.region, 'tik': z.tik, 'num': z.uik_num, 'voters': z.registered, 'ballots': z.valid + z.invalid,
                  'er': z[[c for c in z.columns if 'ЕДИНАЯ РОССИЯ' in c][0]]})
M = pd.read_csv(f'{PF}/analysis_weather/tik_area_map_6elections.csv')
a = a.merge(M[M.year == 2021][['region', 'tik', 'area_id']], on=['region', 'tik'], how='left')
b = b.merge(M[M.year == 2026][['region', 'tik', 'area_id']], on=['region', 'tik'], how='left')
a = a[(a.voters > 0) & a.num.notna() & a.area_id.notna()]; b = b[(b.voters > 0) & b.num.notna() & b.area_id.notna()]
for d in (a, b): d['to'] = d.ballots / d.voters * 100; d['ers'] = d.er / d.ballots * 100
X = pd.read_csv(f'{OUT}/border_areas.csv')[['area_id', 'hit_26', 'log26', 'urban', 'lpop']]

# --- сшивка участков: тот же номер в том же районе, список изменился не более чем вдвое
m = a.merge(b, on=['region', 'area_id', 'num'], suffixes=('_21', '_26'))
m['r'] = m.voters_26 / m.voters_21
print('УИК 2021/2026:', a.groupby('region').size().to_dict(), b.groupby('region').size().to_dict())
print('совпал номер в том же районе:', m.groupby('region').size().to_dict(), '| из них список в пределах 0,5–2:', m[(m.r > .5) & (m.r < 2)].groupby('region').size().to_dict())
m = m[(m.r > .5) & (m.r < 2) & (m.voters_21 >= 50)].copy()
m['d_to'] = m.to_26 - m.to_21; m['d_ers'] = m.ers_26 - m.ers_21; m['d_list'] = (m.r - 1) * 100
m['collapse'] = m.d_to < -20
m = m.merge(X, on='area_id'); m.to_csv(f'{OUT}/border_uik_matched.csv', index=False)

# --- район: среднее (все участки вместе), медианный участок, доля «обвалившихся», закрытые участки
g = m.groupby('area_id')
D = pd.DataFrame({'region': g.region.first(), 'n_uik': g.size(),
                  'd_mean': g.apply(lambda d: d.ballots_26.sum() / d.voters_26.sum() * 100 - d.ballots_21.sum() / d.voters_21.sum() * 100),
                  'd_median': g.d_to.median(), 'd_q25': g.d_to.quantile(.25), 'd_q75': g.d_to.quantile(.75),
                  'share_collapse': g.collapse.mean() * 100, 'd_list_median': g.d_list.median(),
                  'd_ers_median': g.d_ers.median()}).reset_index()
n21 = a.groupby('area_id').size().rename('uik21'); n26 = b.groupby('area_id').size().rename('uik26')
D = D.merge(n21, on='area_id').merge(n26, on='area_id').merge(X, on='area_id')
D['d_nuik'] = (D.uik26 / D.uik21 - 1) * 100
D['matched_share'] = D.n_uik / D.uik21 * 100
# без обвалившихся участков
nc = m[~m.collapse].groupby('area_id').apply(lambda d: d.ballots_26.sum() / d.voters_26.sum() * 100 - d.ballots_21.sum() / d.voters_21.sum() * 100).rename('d_mean_nocollapse')
D = D.merge(nc, on='area_id', how='left'); D.to_csv(f'{OUT}/border_uik_by_area.csv', index=False)
rows = []
for samp, d in [('все три области', D), ('без Курской области (там участки перенумерованы)', D[D.region != 'Курская область'])]:
    for dep in ['d_mean', 'd_median', 'd_q25', 'd_q75', 'd_mean_nocollapse', 'share_collapse', 'd_list_median', 'd_ers_median', 'd_nuik']:
        mm = smf.ols(f'{dep} ~ log26 + C(region) + urban + lpop', d).fit(cov_type='HC1')
        rows.append(dict(sample=samp, dep=dep, b=mm.params['log26'], se=mm.bse['log26'], p=mm.pvalues['log26'], n=int(mm.nobs)))
# участки: внутри района, падение явки против сокращения списка
mm = smf.ols('d_to ~ d_list + C(area_id)', m).fit(cov_type='cluster', cov_kwds={'groups': m.area_id})
rows.append(dict(sample='участки, внутри района', dep='d_to на 1% списка', b=mm.params['d_list'], se=mm.bse['d_list'], p=mm.pvalues['d_list'], n=int(mm.nobs)))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/estimates_border_uik.csv', index=False)
pd.set_option('display.width', 220)
print(R.assign(b=R.b.round(2), se=R.se.round(2), p=R.p.round(3)).to_string())
m['bin'] = pd.cut(m.hit_26, [-1, 9, 99, 499, 1e9], labels=['0–9', '10–99', '100–499', '500+'])
T = m.groupby('bin').agg(n_uik=('num', 'size'), n_areas=('area_id', 'nunique'), d_to_median=('d_to', 'median'), d_to_q10=('d_to', lambda s: s.quantile(.1)),
                         d_to_q90=('d_to', lambda s: s.quantile(.9)), collapse_pct=('collapse', lambda s: s.mean() * 100),
                         d_list_median=('d_list', 'median'), d_ers_median=('d_ers', 'median'),
                         to21=('to_21', 'median'), to26=('to_26', 'median')).round(1)
T.to_csv(f'{OUT}/border_uik_bins.csv'); print(T)
print(D.groupby('region')[['uik21', 'uik26', 'n_uik']].sum())
# --- без сшивки участков (годится и для Курской области): квантили явки по участкам района в 2021 и 2026
def q(d, name):
    g = d.groupby('area_id').to
    return pd.DataFrame({f'med_{name}': g.median(), f'q25_{name}': g.quantile(.25), f'q75_{name}': g.quantile(.75), f'low_{name}': g.apply(lambda s: (s < 30).mean() * 100),
                         f'n_{name}': g.size()})
Q = q(a, '21').join(q(b, '26')).reset_index().merge(X, on='area_id').merge(pd.concat([a, b]).drop_duplicates('area_id')[['area_id', 'region']], on='area_id')
for k in ['med', 'q25', 'q75', 'low']: Q['d_' + k] = Q[f'{k}_26'] - Q[f'{k}_21']
Q.to_csv(f'{OUT}/border_uik_quantiles.csv', index=False)
rows2 = []
for samp, d in [('все три области', Q), ('без Суджанского и Глушковского районов', Q[Q.med_26 > 35])] + [(r, Q[Q.region == r]) for r in B3]:
    for dep in ['d_med', 'd_q25', 'd_q75', 'd_low']:
        f = f'{dep} ~ log26 + urban + lpop' + (' + C(region)' if d.region.nunique() > 1 else '')
        mm = smf.ols(f, d).fit(cov_type='HC1'); rows2.append(dict(sample=samp, dep=dep, b=mm.params['log26'], se=mm.bse['log26'], p=mm.pvalues['log26'], n=int(mm.nobs)))
R2 = pd.DataFrame(rows2); R2.to_csv(f'{OUT}/estimates_border_uik_quantiles.csv', index=False)
print(R2.assign(b=R2.b.round(2), se=R2.se.round(2), p=R2.p.round(3)).to_string())
print(Q.sort_values('hit_26').tail(12)[['area_id', 'region', 'hit_26', 'n_21', 'n_26', 'med_21', 'med_26', 'q25_26', 'q75_26', 'low_26']].round(1).to_string())
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True, sharex=True)
for a_, bn in zip(ax, T.index):
    d = m[m.bin == bn]; a_.hist(d.d_to, bins=np.arange(-80, 61, 5), color='0.3'); a_.axvline(0, color='0.75', lw=0.7)
    a_.set_title(f'Ударов по району: {bn}', fontsize=10, loc='left')
ax[0].set_ylabel('Число участков'); fig.supxlabel('Изменение явки на участке с 2021 по 2026 год, процентные пункты', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_border_uik_hist.png', dpi=200)
