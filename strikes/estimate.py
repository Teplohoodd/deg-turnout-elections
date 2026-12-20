"""Удары по территории России -> явка и голос за власть. Запуск: python estimate.py <out>
Читает out/panel_strikes_6elections.csv, пишет out/estimates_*.csv."""
import sys, warnings
import numpy as np, pandas as pd
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
OUT = sys.argv[1]
P = pd.read_csv(f'{OUT}/panel_strikes_6elections.csv')
P = P[P.in_all_years & P.pop2020.notna()].copy()
FRONT = ['Белгородская область', 'Курская область', 'Брянская область', 'Республика Крым', 'город Севастополь']
P['front'] = P.region.isin(FRONT)
OUTC = {'turnout': 'явка, п.п.', 'inc_share': 'доля власти от бюллетеней, п.п.', 'inc_abs': 'голоса за власть от списка, п.п.'}

def expo(d, tag):
    d = d.copy()
    d['any'] = (d[f'hit_{tag}'] > 0).astype(float)
    d['log'] = np.log1p(d[f'hit_{tag}'])
    d['logpc'] = np.log1p(d[f'hit_{tag}'] / d.pop2020 * 1e4)
    d['cas'] = (d[f'cas_{tag}'] > 0).astype(float)
    d['destr'] = (d[f'destr_{tag}'] > 0).astype(float)
    d['ucdp'] = (d[f'ucdp_{tag}'] > 0).astype(float)
    d['anyev'] = (d[f'ev_{tag}'] > 0).astype(float)
    d['ge5'] = (d[f'hit_{tag}'] >= 5).astype(float)
    return d

def fit(d, y, x, absorb, w=None):
    d = d.dropna(subset=[y, x]).copy()
    ab = d[absorb].astype('category') if absorb else None
    X = d[[x]] if absorb else d[[x]].assign(const=1.0)
    m = AbsorbingLS(d[y], X, absorb=ab, weights=(d[w] if w else None)).fit(cov_type='clustered', clusters=d.region.astype('category').cat.codes)
    return dict(b=m.params[x], se=m.std_errors[x], p=m.pvalues[x], n=int(m.nobs), n_treated=int((d[x] > 0).sum()))

# ---------- 1. Длинные разности внутри региона
W = P.pivot(index='area_id', columns='year', values=list(OUTC))
A = P.drop_duplicates('area_id').set_index('area_id')
rows = []
PAIRS = [('2021→2026 (Госдума)', 2021, 2026, '26', 'эффект'), ('2016→2021 (Госдума), плацебо', 2016, 2021, '26', 'плацебо'),
         ('2018→2024 (президент)', 2018, 2024, '24', 'эффект'), ('2011→2016 (Госдума), плацебо', 2011, 2016, '26', 'плацебо'),
         ('2011→2018, плацебо для 2024', 2011, 2018, '24', 'плацебо')]
SAMPLES = {'все регионы': lambda d: d, 'без прифронтовых': lambda d: d[~d.front], 'только прифронтовые': lambda d: d[d.front]}
for label, y0, y1, tag, kind in PAIRS:
    D = expo(A, tag)
    for y in OUTC: D['d_' + y] = W[y][y1] - W[y][y0]
    for sname, sf in SAMPLES.items():
        d = sf(D)
        for x in ['any', 'ge5', 'log', 'logpc', 'cas', 'destr', 'ucdp', 'anyev']:
            if x != 'any' and sname == 'только прифронтовые' and x not in ('log', 'ge5'): continue
            for y in OUTC:
                for fe, ab in [('регион', ['region']), ('нет', None)]:
                    if fe == 'нет' and x not in ('any', 'log'): continue
                    try: r = fit(d, 'd_' + y, x, ab)
                    except Exception as e: continue
                    rows.append(dict(period=label, kind=kind, sample=sname, exposure=x, outcome=y, fe=fe, weights='нет', **r))
        for y in OUTC:
            r = fit(sf(D), 'd_' + y, 'any', ['region'], w='voters_2021'); rows.append(dict(period=label, kind=kind, sample=sname, exposure='any', outcome=y, fe='регион', weights='избиратели 2021', **r))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/estimates_longdiff.csv', index=False)

# ---------- 2. Событийная панель: район + регион×год, взаимодействие «район под ударами к 2026» × год (база 2021)
rows = []
for sname, sf in SAMPLES.items():
    d = expo(sf(P), '26'); d['ry'] = d.region + d.year.astype(str)
    for x in ['any', 'log']:
        for yr in [2011, 2016, 2018, 2024, 2026]: d[f'{x}_{yr}'] = d[x] * (d.year == yr)
        xs = [f'{x}_{yr}' for yr in [2011, 2016, 2018, 2024, 2026]]
        for y in OUTC:
            dd = d.dropna(subset=[y])
            m = AbsorbingLS(dd[y], dd[xs], absorb=dd[['area_id', 'ry']].astype('category')).fit(cov_type='clustered', clusters=dd.region.astype('category').cat.codes)
            for c in xs: rows.append(dict(sample=sname, exposure=x, outcome=y, year=int(c[-4:]), b=m.params[c], se=m.std_errors[c], p=m.pvalues[c], n=int(m.nobs)))
ES = pd.DataFrame(rows); ES.to_csv(f'{OUT}/estimates_eventstudy.csv', index=False)

# ---------- 3. Между регионами: все события (включая известные только до области) на 10 тыс. жителей
g = pd.read_csv(f'{OUT}/ng_events_areas.csv.gz', parse_dates=['date'])
NGREG = {'Москва': 'город Москва', 'Санкт-Петербург': 'город Санкт-Петербург', 'Крым и Севастополь': None, 'Татарстан': 'Республика Татарстан (Татарстан)'}
regs = sorted(P.region.unique())
def match(r):
    if r in NGREG: return NGREG[r]
    c = [x for x in regs if x == r or x.replace('Республика ', '') == r or r in x]
    return c[0] if c else None
g['reg'] = g.region.map({r: match(r) for r in g.region.unique()})
ev = g[(g.date < '2026-09-18') & (g.cat != 'intercept')].groupby('reg').size().rename('hits')
ev_all = g[g.date < '2026-09-18'].groupby('reg').size().rename('events')
RG = P.groupby(['region', 'year'])[['voters', 'ballots', 'inc']].sum().reset_index()
RG['turnout'] = RG.ballots / RG.voters * 100; RG['inc_share'] = RG.inc / RG.ballots * 100; RG['inc_abs'] = RG.inc / RG.voters * 100
RW = RG.pivot(index='region', columns='year', values=list(OUTC))
RA = P.drop_duplicates('area_id').groupby('region').agg(pop=('pop2020', 'sum'), front=('front', 'first')).join(ev).join(ev_all).fillna(0)
RA['log'] = np.log1p(RA.hits / RA['pop'] * 1e5); RA['log_all'] = np.log1p(RA.events / RA['pop'] * 1e5); RA['region'] = RA.index
rows = []
for label, y0, y1 in [('2021→2026', 2021, 2026), ('2016→2021 плацебо', 2016, 2021), ('2018→2024', 2018, 2024), ('2011→2016 плацебо', 2011, 2016)]:
    for sname, d in [('все регионы', RA), ('без прифронтовых', RA[~RA.front.astype(bool)])]:
        for x in ['log', 'log_all']:
            for y in OUTC:
                d2 = d.assign(dy=RW[y][y1] - RW[y][y0])
                rows.append(dict(period=label, sample=sname, exposure=x, outcome=y, **fit(d2, 'dy', x, None)))
RR = pd.DataFrame(rows); RR.to_csv(f'{OUT}/estimates_regions.csv', index=False)
RA.join(RW['turnout'].add_prefix('turnout_')).join(RW['inc_share'].add_prefix('inc_share_')).to_csv(f'{OUT}/strikes_regions.csv')

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
f = lambda d: d.assign(b=d.b.round(2), se=d.se.round(2), p=d.p.round(3))
print(f(R[(R.fe == 'регион') & (R.weights == 'нет') & R.exposure.isin(['any', 'log'])]).to_string())
print(f(ES[ES.exposure == 'any']).to_string())
print(f(RR[RR.exposure == 'log']).to_string())
