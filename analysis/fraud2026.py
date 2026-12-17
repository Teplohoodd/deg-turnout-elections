"""Election forensics for the 2026 State Duma election (United Russia, party list),
compared with 2011, 2016 and 2021. Paper ballots only (2021 DEG precincts dropped,
2026 data contain no DEG).

Usage:  python fraud2026.py [--data ../data/raw] [--out ./results_fraud2026]

Outputs:
  national_forensics.csv          excess ER votes (Shpilkin), integer peaks, high-high share
  region_forensics_2011_2026.csv  the same by region
  alt_reference_2026.csv          excess with the reference ER share from the previous election
  did_newgov.csv                  regional DiD: new governor since 20.09.2021 vs the rest
  fig_fraud_excess.png
"""
import argparse, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

YEARS = [2011, 2016, 2021, 2026]
SEED = 42
ACC = '#b5532a'
RMAP = {'Город Москва': 'город Москва', 'Город Санкт-Петербург': 'город Санкт-Петербург',
        'Кемеровская область - Кузбасс': 'Кемеровская область',
        'Ханты-Мансийский автономный округ': 'Ханты-Мансийский автономный округ - Югра'}
# head of region took office (incl. acting) between 20.09.2021 and the 2026 election;
# source: en.wikipedia.org/wiki/List_of_heads_of_federal_subjects_of_Russia (accessed 2026-12-16)
NEWGOV = {'Республика Алтай': '2024-10', 'Республика Дагестан': '2026-05', 'Республика Коми': '2024-11',
          'Республика Марий Эл': '2022-05', 'Удмуртская Республика': '2026-07', 'Хабаровский край': '2024-05',
          'Красноярский край': '2023-04', 'Белгородская область': '2026-05', 'Брянская область': '2026-05',
          'Калининградская область': '2024-05', 'Кемеровская область': '2024-05', 'Кировская область': '2022-05',
          'Курская область': '2024-12', 'Новгородская область': '2025-02', 'Омская область': '2023-03',
          'Оренбургская область': '2025-03', 'Ростовская область': '2024-11', 'Рязанская область': '2022-05',
          'Самарская область': '2024-05', 'Саратовская область': '2022-05', 'Смоленская область': '2023-03',
          'Свердловская область': '2025-03', 'Тамбовская область': '2024-11', 'Томская область': '2022-05',
          'Тульская область': '2024-05', 'Тверская область': '2025-11', 'Владимирская область': '2021-10',
          'Вологодская область': '2023-10', 'Ярославская область': '2021-10', 'Еврейская автономная область': '2024-11',
          'Чукотский автономный округ': '2023-03', 'Ханты-Мансийский автономный округ - Югра': '2024-05',
          'Ненецкий автономный округ': '2025-03'}


def find(cols, *pats, excl=()):
    return [c for c in cols if all(re.search(p, c, re.I) for p in pats)
            and not any(re.search(e, c, re.I) for e in excl)][0]


def load(data):
    out = []
    for y in YEARS:
        with zipfile.ZipFile(data / f'{y}.csv.zip') as z:
            df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
        c = df.columns
        if y == 2026:
            o = pd.DataFrame({'region': df.region, 'tik': df.tik, 'uik': df.uik, 'reg': df.registered,
                              'invalid': df.invalid, 'valid': df.valid, 'er': df[find(c, 'ЕДИНАЯ РОССИЯ')]})
        else:
            o = pd.DataFrame({'region': df.region, 'tik': df.tik, 'uik': df.uik,
                              'reg': df[find(c, r'^Число избирателей', r'(внесенн|включенн)')],
                              'invalid': df[find(c, r'^Число недействительн')],
                              'valid': df[find(c, r'^Число действительн')],
                              'er': df[find(c, 'единая россия')]})
        o['year'] = y
        out.append(o)
    P = pd.concat(out, ignore_index=True)
    for k in ['reg', 'invalid', 'valid', 'er']:
        P[k] = pd.to_numeric(P[k], errors='coerce').fillna(0)
    P['region'] = P.region.str.strip().replace(RMAP)
    deg21 = (P.year == 2021) & ((P.tik == 'Дистанционное электронное голосование') |
                                ((P.region == 'город Москва') & P.uik.isin([f'УИК №{k}' for k in range(5001, 5016)])))
    P = P[~deg21 & ~P.region.str.contains('Зарубеж|Байконур|Иностранные', na=False) & (P.reg > 0)].copy()
    P['ballots'] = P.valid + P.invalid
    P['turn'] = (P.ballots / P.reg).clip(upper=1.5)
    P['er_sh'] = np.where(P.valid > 0, P.er / P.valid, np.nan)
    return P


def frac(x):
    v = 100 * x
    return np.abs(v - np.round(v))


def shpilkin(g):
    """Turnout mode, ER share among precincts within +-2.5 pp of it, and excess ER votes above the mode."""
    ok = g.turn.between(0, 1)
    w = np.histogram(g.turn[ok], bins=100, range=(0, 1), weights=g.reg[ok])[0]
    m = (np.argmax(np.convolve(w, np.ones(3) / 3, 'same')) + 0.5) / 100
    near = ok & (np.abs(g.turn - m) <= 0.025)
    s0 = g.er[near].sum() / max(g.valid[near].sum(), 1)
    honest_valid = np.minimum(g.valid, (g.valid - g.er) / (1 - s0))
    excess = np.where(ok & (g.turn > m), g.valid - honest_valid, 0).clip(min=0)
    return m, s0, excess


def forensics(P):
    parts = []
    for (r, y), g in P.groupby(['region', 'year']):
        g = g.copy()
        g['mode'], g['s0'], g['excess'] = shpilkin(g)
        parts.append(g)
    P = pd.concat(parts)
    big = (P.reg >= 100) & (P.valid >= 100)
    P['int_both'] = big & (frac(P.turn) < 0.05) & (frac(P.er_sh) < 0.05)
    P['half_both'] = big & (np.abs(frac(P.turn) - 0.5) < 0.05) & (np.abs(frac(P.er_sh) - 0.5) < 0.05)
    P['hh'] = (P.turn > 0.8) & (P.er_sh > 0.8)
    rows = []
    for y, g in P.groupby('year'):
        ex, er, v, b, reg = g.excess.sum(), g.er.sum(), g.valid.sum(), g.ballots.sum(), g.reg.sum()
        dig = (np.round(1000 * g.er_sh[big.loc[g.index]]) % 10).astype(int)
        cnt = np.bincount(dig, minlength=10)
        rows.append(dict(year=y, er_off=100 * er / v, turn_off=100 * b / reg, excess_M=ex / 1e6,
                         excess_pct_of_er=100 * ex / er, er_corr=100 * (er - ex) / (v - ex),
                         turn_corr=100 * (b - ex) / reg, int_both=int(g.int_both.sum()),
                         half_both=int(g.half_both.sum()), int_er_peak=cnt[0],
                         other_tenths_mean=cnt[1:].mean(), peak_ratio=cnt[0] / cnt[1:].mean(),
                         hh_votes_share=100 * g.ballots[g.hh].sum() / b,
                         hh_er_share_of_er=100 * g.er[g.hh].sum() / er))
        # national variant: one reference (mode and ER share) for the whole country
        mN, s0N, exN = shpilkin(g)
        rows[-1].update(nat_mode=mN, nat_s0=s0N, nat_excess_M=exN.sum() / 1e6,
                        nat_er_corr=100 * (er - exN.sum()) / (v - exN.sum()),
                        nat_turn_corr=100 * (b - exN.sum()) / reg)
    Y = pd.DataFrame(rows).set_index('year')
    R = (P.groupby(['region', 'year'])
         .agg(reg=('reg', 'sum'), er=('er', 'sum'), valid=('valid', 'sum'), ballots=('ballots', 'sum'),
              excess=('excess', 'sum'), mode=('mode', 'first'), s0=('s0', 'first'),
              int_both=('int_both', 'sum'), half_both=('half_both', 'sum'), n=('reg', 'size'))
         .reset_index())
    R['er_off'] = 100 * R.er / R.valid
    R['turn'] = 100 * R.ballots / R.reg
    R['exc_share'] = 100 * R.excess / R.valid
    R['er_corr'] = 100 * (R.er - R.excess) / (R.valid - R.excess)
    R['s0p'], R['modep'] = 100 * R.s0, 100 * R['mode']
    return P, Y, R


def alt_reference(P, R, year, ref):
    """Excess ER votes when the honest ER share is the reference share of an earlier election (all precincts)."""
    s0r = R[R.year == ref].set_index('region').s0
    g = P[P.year == year].copy()
    g['s0r'] = g.region.map(s0r)
    g = g[g.s0r.notna()]
    ex = (g.er - (g.valid - g.er) * g.s0r / (1 - g.s0r)).clip(lower=0)
    return dict(year=year, ref=ref, excess_M=ex.sum() / 1e6,
                er_corr=100 * (g.er.sum() - ex.sum()) / (g.valid.sum() - ex.sum()))


def nat_prior(P, year, ref):
    """National mode of `year`, national reference ER share of `ref` (variants 2 and 3 combined)."""
    s_ref = shpilkin(P[P.year == ref])[1]
    g = P[P.year == year]
    m = shpilkin(g)[0]
    ok = g.turn.between(0, 1)
    hv = np.minimum(g.valid, (g.valid - g.er) / (1 - s_ref))
    ex = np.where(ok & (g.turn > m), g.valid - hv, 0).clip(min=0).sum()
    return dict(year=year, ref=f'national {ref}', excess_M=ex / 1e6,
                er_corr=100 * (g.er.sum() - ex) / (g.valid.sum() - ex))


def did2(R, var, a, b, treated, rng, nperm=5000):
    w = R.pivot(index='region', columns='year', values=var)[[a, b]].dropna()
    d = w[b] - w[a]
    t = d.index.isin(treated)
    est = d[t].mean() - d[~t].mean()
    perm = np.array([(lambda tt: d[tt].mean() - d[~tt].mean())(rng.permutation(t)) for _ in range(nperm)])
    return est, (np.abs(perm) >= abs(est)).mean(), int(t.sum()), int((~t).sum())


def figure(Y, R, alt, out):
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 400, 'savefig.bbox': 'tight', 'legend.frameon': False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.45))
    yrs = list(Y.index)
    a.plot(yrs, Y.excess_M, '-o', color='black', lw=1.4, ms=4, label='Опора своя для каждого региона, те же выборы\n(стандартный метод Шпилькина)')
    a.plot([2021, 2026], [alt[(2021, 2016)], alt[(2026, 2021)]], '--s', color=ACC, lw=1.4, ms=4,
           label='Опора своя для каждого региона,\nдоля ЕР взята с прошлых выборов')
    a.plot(yrs, Y.nat_excess_M, ':^', color='#6B6B6B', lw=1.2, ms=4, label='Одна опора на всю страну, те же выборы')
    a.annotate('%.1f млн' % Y.loc[2026, 'nat_excess_M'], (2026, Y.loc[2026, 'nat_excess_M']), xytext=(-6, 6),
               textcoords='offset points', ha='right', fontsize=8, color='#6B6B6B')
    a.annotate('%.1f млн' % alt[(2026, 2021)], (2026, alt[(2026, 2021)]), xytext=(-6, 6),
               textcoords='offset points', ha='right', fontsize=8, color=ACC)
    a.annotate('%.1f млн' % Y.loc[2026, 'excess_M'], (2026, Y.loc[2026, 'excess_M']), xytext=(-6, -12),
               textcoords='offset points', ha='right', fontsize=8)
    a.set_xticks(yrs); a.set_ylim(0, 20); a.set_xlim(2009.5, 2027.5)
    a.set_ylabel('Оценка вброшенных голосов за ЕР, млн'); a.legend(loc='upper left', bbox_to_anchor=(-0.22, -0.16), handlelength=2.2, labelspacing=0.6, ncol=1)
    a.text(-0.18, 1.02, 'a', transform=a.transAxes, fontweight='bold', fontsize=10)
    s = R.pivot(index='region', columns='year', values='s0p')[[2021, 2026]].dropna()
    b.scatter(s[2021], s[2026], s=10, color='black', alpha=0.7, lw=0)
    lim = [15, float(np.ceil(s.values.max() + 3))]
    b.plot(lim, lim, color='#6B6B6B', lw=0.8, ls=':')
    b.text(60, 40, 'линия равенства:\nдоля не изменилась', fontsize=7, color='#6B6B6B')
    b.set_xlim(lim); b.set_ylim(lim)
    b.set_xlabel('Доля ЕР на опорных участках\nрегиона, 2021, %')
    b.set_ylabel('Доля ЕР на опорных участках\nрегиона, 2026, %')
    b.text(-0.18, 1.02, 'b', transform=b.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(out / 'fig_fraud_excess.png')
    plt.close(fig)


def figure2(P, R, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.5))
    big = (P.reg >= 100) & (P.valid >= 100)
    for i, (y, col) in enumerate([(2021, '#6B6B6B'), (2026, ACC)]):
        g = P[(P.year == y) & big]
        dig = (np.round(1000 * g.er_sh) % 10).astype(int)
        cnt = np.bincount(dig, minlength=10)
        a.plot(np.arange(10), cnt / cnt[1:].mean(), '-o' if y == 2026 else '--s', color=col,
               ms=4, lw=1.2, label=str(y))
    a.axhline(1, color='black', lw=0.6, ls=':')
    a.set_xticks(range(10)); a.set_xticklabels(['.%d' % d for d in range(10)])
    a.set_ylim(0.9, 1.27)
    a.set_xlabel('Цифра десятых в доле ЕР на участке (.0 = целый процент)')
    a.set_ylabel('Число участков, в долях от среднего\nпо цифрам .1–.9')
    a.legend(loc='upper right')
    a.text(-0.18, 1.02, 'a', transform=a.transAxes, fontweight='bold', fontsize=10)
    w = R.pivot(index='region', columns='year', values='exc_share')[[2021, 2026]].dropna()
    t = w.index.isin(NEWGOV)
    b.scatter(w[2021][~t], w[2026][~t], s=12, color='black', alpha=0.7, lw=0, label='Губернатор тот же')
    b.scatter(w[2021][t], w[2026][t], s=14, facecolor='none', edgecolor=ACC, lw=0.9, label='Новый губернатор')
    hi = float(np.ceil(w.values.max() + 2))
    b.plot([0, hi], [0, hi], color='#6B6B6B', lw=0.8, ls=':')
    b.set_xlim(-1, hi); b.set_ylim(-1, hi)
    b.set_xlabel('Вброшенные голоса за ЕР, 2021,\n% от действительных бюллетеней')
    b.set_ylabel('Вброшенные голоса за ЕР, 2026,\n% от действительных бюллетеней')
    b.legend(loc='upper left', handletextpad=0.2)
    b.text(-0.18, 1.02, 'b', transform=b.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(out / 'fig_fraud_regions.png')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data/raw')
    ap.add_argument('--out', default='./results_fraud2026')
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    P, Y, R = forensics(load(data))
    Y.to_csv(out / 'national_forensics.csv')
    R.to_csv(out / 'region_forensics_2011_2026.csv', index=False)
    A = pd.DataFrame([alt_reference(P, R, 2026, 2021), alt_reference(P, R, 2026, 2016),
                      alt_reference(P, R, 2021, 2016), nat_prior(P, 2026, 2021), nat_prior(P, 2021, 2016)])
    A.to_csv(out / 'alt_reference_2026.csv', index=False)
    alt = {(r.year, r.ref): r.excess_M for r in A.itertuples()}
    W = R.pivot(index='region', columns='year', values='exc_share')
    rho = {f'{x}-{y}': spearmanr(*W[[x, y]].dropna().T.values)[0]
           for x, y in [(2011, 2016), (2016, 2021), (2021, 2026), (2011, 2026)]}
    rows = []
    for var, lab in [('er_off', 'ЕР офиц., п.п.'), ('er_corr', 'ЕР после коррекции, п.п.'), ('turn', 'Явка, п.п.'),
                     ('exc_share', 'Лишние голоса ЕР, % действ.'), ('s0p', 'Доля ЕР у модальных УИК, п.п.'),
                     ('modep', 'Модальная явка, п.п.')]:
        for x, y in [(2021, 2026), (2016, 2021)]:
            e, p, nt, nc = did2(R, var, x, y, NEWGOV, rng)
            rows.append(dict(outcome=lab, period=f'{x}→{y}', did=round(e, 2), perm_p=round(p, 3),
                             n_treat=nt, n_ctrl=nc))
    pd.DataFrame(rows).to_csv(out / 'did_newgov.csv', index=False)
    figure(Y, R, alt, out)
    figure2(P, R, out)
    print(Y.round(2).T)
    print(A.round(2))
    print('Spearman of regional excess share:', {k: round(v, 2) for k, v in rho.items()})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
