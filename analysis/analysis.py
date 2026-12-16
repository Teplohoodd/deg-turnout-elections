"""Replication code: effect of remote electronic voting (DEG) on turnout,
Russian State Duma elections 2003-2021, with corrections for electoral anomalies.

Usage:  python analysis.py [--data DIR] [--out DIR]
Reads precinct data (Shpilkin/Kobak archive, github.com/dkobak/elections) from DIR
(default ../data/raw; missing years are downloaded there) and writes tables and
figures into OUT (default ./results).
"""
import argparse, os, re, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

YEARS = [2003, 2007, 2011, 2016, 2021]
URL = "https://raw.githubusercontent.com/dkobak/elections/master/data/{y}.csv.zip"
DEG = {'город Москва', 'Курская область', 'Мурманская область', 'Нижегородская область',
       'Ростовская область', 'Ярославская область', 'город Севастополь'}
# merged regions are mapped to 2021 borders
RMAP = {'Город Москва': 'город Москва', 'Город Санкт-Петербург': 'город Санкт-Петербург',
        'Кемеровская область - Кузбасс': 'Кемеровская область',
        'Ханты-Мансийский автономный округ': 'Ханты-Мансийский автономный округ - Югра',
        'Пермская область': 'Пермский край', 'Коми-Пермяцкий автономный округ': 'Пермский край',
        'Камчатская область': 'Камчатский край', 'Корякский автономный округ': 'Камчатский край',
        'Таймырский (Долгано-Ненецкий) автономный округ': 'Красноярский край',
        'Эвенкийский автономный округ': 'Красноярский край',
        'Усть-Ордынский Бурятский автономный округ': 'Иркутская область',
        'Читинская область': 'Забайкальский край', 'Агинский Бурятский автономный округ': 'Забайкальский край'}
SEED = 42


def load_raw(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = {}
    for y in YEARS:
        p = data_dir / f"{y}.csv.zip"
        if not p.exists():
            urllib.request.urlretrieve(URL.format(y=y), p)
        with zipfile.ZipFile(p) as z:
            raw[y] = pd.read_csv(z.open(z.namelist()[0]))
    return raw


def _find(cols, *pats, excl=()):
    return [c for c in cols if all(re.search(p, c, re.I) for p in pats)
            and not any(re.search(e, c, re.I) for e in excl)][0]


def harmonize(raw):
    out = []
    for y, df in raw.items():
        c = df.columns
        o = pd.DataFrame({
            'year': y, 'region': df.region.str.strip(), 'tik': df.tik, 'uik': df.uik,
            'reg': df[_find(c, r'^Число избирателей', r'(внесенн|включенн)')],
            'early': df[_find(c, r'бюллетен', r'досрочно')],
            'ins': df[_find(c, r'бюллетен', r'выдан', r'(в помещени|на избирательном участке)', excl=[r'вне ', r'досрочно'])],
            'out': df[_find(c, r'бюллетен', r'выдан', r'вне помещени')],
            'invalid': df[_find(c, r'^Число недействительн')],
            'valid': df[_find(c, r'^Число действительн')],
            'er': df[_find(c, r'единая россия')]})
        out.append(o)
    P = pd.concat(out, ignore_index=True)
    for c in ['reg', 'early', 'ins', 'out', 'invalid', 'valid', 'er']:
        P[c] = pd.to_numeric(P[c], errors='coerce').fillna(0)
    P['issued'] = P.early + P.ins + P.out
    moscow_deg = (P.region == 'город Москва') & P.uik.isin([f'УИК №{k}' for k in range(5001, 5016)])
    P['is_deg'] = (P.year == 2021) & ((P.tik == 'Дистанционное электронное голосование') | moscow_deg)
    P['region_h'] = P.region.replace(RMAP)
    P = P[P.region_h != 'Зарубежная территория'].copy()
    P['turn'] = np.where(P.reg > 0, P.issued / P.reg, np.nan)
    P['er_sh'] = np.where(P.valid > 0, P.er / P.valid, np.nan)
    return P


def frac(x):
    v = 100 * x
    return np.abs(v - np.round(v))


def flag_anomalies(P):
    # Kobak et al. (2016): integer percentages within +-0.05 pp, precincts with >=100 voters
    P['int_both'] = (P.reg >= 100) & (frac(P.turn) < 0.05) & (P.valid >= 100) & (frac(P.er_sh) < 0.05)
    P['ctrl_both'] = ((P.reg >= 100) & (np.abs(frac(P.turn) - 0.5) < 0.05)
                      & (P.valid >= 100) & (np.abs(frac(P.er_sh) - 0.5) < 0.05))
    parts = []
    for _, g in P.groupby(['region_h', 'year']):
        g = g.copy()
        ok = (g.reg > 0) & (~g.is_deg) & g.turn.between(0, 1)
        w = np.histogram(g.loc[ok, 'turn'], bins=100, range=(0, 1), weights=g.loc[ok, 'reg'])[0]
        m = (np.argmax(np.convolve(w, np.ones(3) / 3, 'same')) + 0.5) / 100   # turnout mode
        near = ok & (np.abs(g.turn - m) <= 0.025)
        s0 = g.loc[near, 'er'].sum() / max(g.loc[near, 'valid'].sum(), 1)    # ER share at the mode
        above = ok & (g.turn > m)
        honest_valid = np.minimum(g.valid, (g.valid - g.er) / (1 - s0))
        g['issued_shp'] = np.where(above, g.issued - (g.valid - honest_valid), g.issued).clip(min=0)
        g['mode'], g['s0'] = m, s0
        parts.append(g)
    return pd.concat(parts)


def region_panel(P):
    rows = []
    for (r, y), g in P.groupby(['region_h', 'year']):
        nd = ~g.is_deg
        keep = nd & ~g.int_both
        rows.append(dict(
            region_h=r, year=y, reg=g.reg.sum(), issued=g.issued.sum(),
            t_off=g.issued.sum() / g.reg.sum(),
            t_noint=(g.issued[keep].sum() + g.issued[g.is_deg].sum()) / (g.reg[keep].sum() + g.reg[g.is_deg].sum()),
            t_shp=g.issued_shp.sum() / g.reg.sum(),
            deg_share=g.reg[g.is_deg].sum() / g.reg.sum(),
            mode=g['mode'].iloc[0], s0=g.s0.iloc[0]))
    R = pd.DataFrame(rows)
    R['deg'] = R.region_h.isin(DEG)
    R['shp_gap'] = R.t_off - R.t_shp
    for c in ['t_off', 't_noint', 't_shp']:
        R[c + '_pp'] = 100 * R[c]
    return R


def did(R, y, sample, rng, base=2016, post=2021, weights=False, nperm=4000):
    w = R[R.year.isin([base, post]) & R.region_h.isin(sample)].pivot(index='region_h', columns='year', values=y).dropna()
    wt = R[R.year == base].set_index('region_h').reg.reindex(w.index).values
    dl = (w[post] - w[base]).values
    tr = w.index.isin(DEG)
    k = tr.sum()

    def est(m):
        if weights:
            return np.average(dl[m], weights=wt[m]) - np.average(dl[~m], weights=wt[~m])
        return dl[m].mean() - dl[~m].mean()
    e = est(tr)
    rand = lambda n: np.isin(np.arange(n), rng.choice(n, k, replace=False))
    p = (np.abs([est(rand(len(dl))) for _ in range(nperm)]) >= abs(e)).mean()
    ctrl = dl[~tr]
    plac = [(lambda m: ctrl[m].mean() - ctrl[~m].mean())(rand(len(ctrl))) for _ in range(nperm)]
    lo, hi = e - np.quantile(plac, 0.975), e - np.quantile(plac, 0.025)   # Conley-Taber style
    return dict(est=e, lo=lo, hi=hi, perm_p=p, n_treat=int(k), n_ctrl=int((~tr).sum()))


def synth(R, y, target, donors, years=YEARS):
    W = R[R.year.isin(years)].pivot(index='region_h', columns='year', values=y)[years]
    X, t = W.loc[donors].values, W.loc[target].values
    n = len(donors)
    res = minimize(lambda w: ((X[:, :4].T @ w - t[:4]) ** 2).sum(), np.ones(n) / n, bounds=[(0, 1)] * n,
                   constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}], method='SLSQP', options={'maxiter': 500})
    s = X.T @ res.x
    gap = t - s
    return dict(w=pd.Series(res.x, index=donors), actual=t, synth=s, gap=gap,
                rmspe_pre=np.sqrt((gap[:4] ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(Path(__file__).resolve().parent.parent / 'data' / 'raw'))
    ap.add_argument('--out', default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    P = flag_anomalies(harmonize(load_raw(Path(a.data))))
    R = region_panel(P)
    R.to_csv(out / 'region_panel_2003_2021.csv', index=False)
    nat = P.groupby('year')[['issued', 'issued_shp', 'reg']].sum()
    print('national turnout, official:', (nat.issued / nat.reg).round(4).to_dict())
    print('ballots removed by Shpilkin correction, mln:', ((nat.issued - nat.issued_shp) / 1e6).round(2).to_dict())

    r16 = R[R.year == 2016].set_index('region_h')
    anom = set(r16.index[(r16.shp_gap > 0.10) | (r16['mode'] > 0.70)])   # defined pre-treatment
    allr = set(R.region_h)
    samples = {'all': allr, 'no_anomalous_controls': allr - (anom - DEG), 'no_moscow': allr - {'город Москва'},
               'no_moscow_no_anomalous': allr - (anom - DEG) - {'город Москва'}}
    versions = {'t_off_pp': 'official', 't_noint_pp': 'no_integer_pct', 't_shp_pp': 'shpilkin'}

    rows = []
    for y, vn in versions.items():
        for sn, s in samples.items():
            for wts in (False, True):
                r = did(R, y, s, rng, weights=wts); r.update(data=vn, sample=sn, weighted=wts); rows.append(r)
        r = did(R, y, allr, rng, base=2011, post=2016); r.update(data=vn, sample='placebo_2011_2016', weighted=False); rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(out / 'did_results.csv', index=False)
    print(T.round(2).to_string())

    d = R[R.year.isin([2011, 2016, 2021])].copy()
    d['D'] = (d.deg & (d.year == 2021)).astype(int)
    for y in ['t_off_pp', 't_shp_pp']:
        f = smf.ols(f'{y}~D+C(region_h)+C(year)', d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.region_h)[0]})
        print('TWFE', y, round(f.params['D'], 2), 'SE', round(f.bse['D'], 2))

    w = R[R.year.isin([2016, 2021])].pivot(index='region_h', columns='year', values=['t_off_pp', 't_shp_pp', 'deg_share'])
    dr = pd.DataFrame({'d_off': w[('t_off_pp', 2021)] - w[('t_off_pp', 2016)], 'd_shp': w[('t_shp_pp', 2021)] - w[('t_shp_pp', 2016)],
                       'share': 100 * w[('deg_share', 2021)]}).dropna()
    for o in ['d_off', 'd_shp']:
        for lab, dd in [('all', dr), ('no_moscow', dr.drop('город Москва'))]:
            f = smf.ols(f'{o}~share', dd).fit(cov_type='HC1')
            print('dose', o, lab, round(f.params['share'], 3), 'SE', round(f.bse['share'], 3))

    def es(y, s):
        dd = R[R.region_h.isin(s) & (R.region_h != 'город Севастополь')]
        g = dd.groupby(['year', 'deg'])[y].mean().unstack()
        gap = g[True] - g[False]
        return gap - gap[2016], gap
    ES = {}
    for y in ['t_off_pp', 't_shp_pp']:
        for sn in ['all', 'no_moscow']:
            rel, gap = es(y, samples[sn]); ES[(y, sn)] = rel
            b = np.polyfit(YEARS[:4], gap.loc[YEARS[:4]].values, 1)
            print('event study', y, sn, rel.round(2).to_dict(), '| trend-adjusted effect', round(gap[2021] - np.polyval(b, 2021), 2))

    full = R.groupby('region_h').year.nunique(); full = set(full[full == 5].index)
    SY = {}
    srows = []
    for y in ['t_off_pp', 't_shp_pp']:
        for dn, don in [('all', sorted(full - DEG)), ('no_anomalous', sorted(full - DEG - anom))]:
            s = synth(R, y, 'город Москва', don)
            pl = [synth(R, y, x, [z for z in don if z != x]) for x in don]
            ratio = abs(s['gap'][4]) / s['rmspe_pre']
            p_ratio = (1 + sum(abs(q['gap'][4]) / q['rmspe_pre'] >= ratio for q in pl)) / (1 + len(pl))
            p_gap = (1 + sum(abs(q['gap'][4]) >= abs(s['gap'][4]) for q in pl)) / (1 + len(pl))
            srows.append(dict(data=versions[y], donors=dn, effect_2021=s['gap'][4], rmspe_pre=s['rmspe_pre'], p_ratio=p_ratio, p_gap=p_gap,
                              weights='; '.join(f'{k} {v:.2f}' for k, v in s['w'][s['w'] > 0.02].sort_values(ascending=False).items())))
            if dn == 'all':
                SY[y] = s
    pd.DataFrame(srows).to_csv(out / 'synth_moscow.csv', index=False)
    print(pd.DataFrame(srows).round(2).to_string())
    figures(P, R, T, ES, SY, out)


def figures(P, R, T, ES, SY, out):
    INK, ACC, GR = '#1a1a1a', '#b5532a', '#8a8a8a'
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    # Figure 1: anomalies, 2021
    p21 = P[(P.year == 2021) & ~P.is_deg & (P.reg > 0)].copy()
    p21['deg'] = p21.region_h.isin(DEG)
    big = p21.reg >= 100
    ct = pd.Series((np.round(100 * p21.turn[big] * 10) % 10) / 10).value_counts().sort_index()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'wspace': 0.32, 'width_ratios': [1.6, 1]})
    bins = np.arange(0, 101, 1)
    for g, c, lab in [(False, INK, 'остальные регионы'), (True, ACC, 'регионы ДЭГ (очно)')]:
        s = p21[p21.deg == g]
        h, _ = np.histogram(100 * s.turn.clip(0, 1), bins=bins, weights=s.reg)
        a.step(bins[:-1], 100 * h / h.sum(), where='post', color=c, lw=1.1, label=lab)
    a.set_xlabel('Явка на участке, %'); a.set_ylabel('Доля избирателей, %'); a.legend(fontsize=7)
    b.bar(ct.index, ct.values / 1000, width=0.07, color=[ACC if v == 0 else '#bdbdbd' for v in ct.index])
    b.set_xticks(np.arange(0, 1, 0.1)); b.set_xticklabels(['.0'] + [f'.{i}' for i in range(1, 10)])
    b.set_xlabel('Десятые доли явки, %'); b.set_ylabel('Участков, тыс.')
    fig.savefig(out / 'fig_1_anomalies.png'); plt.close(fig)
    # Figure 2: estimates with permutation intervals
    samps = ['all', 'no_anomalous_controls', 'no_moscow', 'no_moscow_no_anomalous']
    labs = ['все регионы', 'без аномальных\nконтролей', 'без Москвы', 'без Москвы\nи аномальных']
    vers = {'official': (INK, 'o', 'официальные'), 'no_integer_pct': (GR, 's', 'без целых %'), 'shpilkin': (ACC, 'D', 'коррекция Шпилькина')}
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for i, s in enumerate(samps):
        for j, (v, (c, m, l)) in enumerate(vers.items()):
            r = T[(T['sample'] == s) & (T.data == v) & (~T.weighted)].iloc[0]
            yy = i + (j - 1) * 0.22
            ax.plot([r.lo, r.hi], [yy, yy], color=c, lw=1)
            ax.plot(r.est, yy, marker=m, color=c, ms=4.5, ls='none', label=l if i == 0 else None)
    ax.axvline(0, color=GR, lw=0.6); ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlabel('Эффект ДЭГ на явку 2016→2021, п.п.'); ax.legend(fontsize=7, loc='lower right')
    fig.savefig(out / 'fig_2_estimates.png'); plt.close(fig)
    # Figure 3: event study and Moscow synthetic control
    yrs = np.array(YEARS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'wspace': 0.32})
    for (y, sn), v in ES.items():
        c = INK if y == 't_off_pp' else ACC; ls = '-' if sn == 'all' else '--'
        a.plot(yrs, v.values, color=c, ls=ls, lw=1.2, marker='o', ms=3.5, mfc=c if ls == '-' else 'white', mec=c,
               label=('официальные' if y == 't_off_pp' else 'коррекция Шпилькина') + (', все регионы' if sn == 'all' else ', без Москвы'))
    a.axhline(0, color=GR, lw=0.5); a.axvspan(2018.5, 2022, color='#f0f0f0', lw=0, zorder=0)
    a.set_xticks(yrs); a.set_xlim(2001.5, 2022); a.set_ylim(-0.6, 10.5)
    a.set_ylabel('ДЭГ − остальные регионы,\nп.п. явки (2016 = 0)'); a.legend(fontsize=7, loc='upper right')
    for y, c in [('t_off_pp', INK), ('t_shp_pp', ACC)]:
        s = SY[y]; nm = 'официальные' if y == 't_off_pp' else 'коррекция Шпилькина'
        b.plot(yrs, s['actual'], color=c, lw=1.2, marker='o', ms=3.5, label=f'Москва, {nm}')
        b.plot(yrs, s['synth'], color=c, lw=1.2, ls='--', marker='o', ms=3.5, mfc='white', mec=c, label=f'синтетическая, {nm}')
    b.axvspan(2018.5, 2022, color='#f0f0f0', lw=0, zorder=0); b.set_xticks(yrs); b.set_xlim(2001.5, 2022); b.set_ylim(14, 66)
    b.set_ylabel('Явка, %'); b.legend(fontsize=7, loc='lower left')
    fig.savefig(out / 'fig_3_trends_moscow.png'); plt.close(fig)


if __name__ == '__main__':
    main()
