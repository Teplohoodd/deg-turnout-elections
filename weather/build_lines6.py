"""Строки протокола и «целые проценты» по районам для 2011, 2016, 2018, 2021, 2024 (и целые проценты для 2026).
Сшивка ТИК -> район: tik_area_map_6elections.csv (из build_shpilkin6.py).
Запуск: python build_lines6.py <папка_project-files> <папка_с_tik_area_map> <папка_вывода>"""
import sys, zipfile
import numpy as np, pandas as pd

PF, MAPDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
REG = {'Кемеровская область': 'Кемеровская область - Кузбасс'}
col = lambda d, p: [c for c in d.columns if p in c][0]

U = pd.read_parquet(f'{PF}/data/elections_uik_2011_2021.parquet')
U = U[U.is_deg != True]
parts = [pd.DataFrame({'year': U.year, 'region': U.region, 'tik': U.tik, 'voters': U.voters_registered,
                       'early': U.ballots_early, 'station': U.ballots_in_station, 'outside': U.ballots_outside,
                       'portable': U.ballots_portable_box, 'ballots': U.valid + U.invalid, 'inc': U.er_votes})]
for y in (2018, 2024):
    d = pd.read_csv(zipfile.ZipFile(f'{PF}/data/raw/{y}.csv.zip').open(f'{y}.csv')); c = d.columns
    # колонки Кобака: 3 избиратели, 5 досрочно, 6 в помещении, 7 вне помещения, 9 переносные ящики, 11 недейств., 12 действ.
    parts.append(pd.DataFrame({'year': y, 'region': d.region.replace(REG), 'tik': d.tik, 'voters': d[c[3]],
                               'early': d[c[5]], 'station': d[c[6]], 'outside': d[c[7]], 'portable': d[c[9]],
                               'ballots': d[c[11]] + d[c[12]], 'inc': d[col(d, 'Путин')]}))
z = pd.read_csv(zipfile.ZipFile(f'{PF}/data/raw/2026.csv.zip').open('2026.csv'))
parts.append(pd.DataFrame({'year': 2026, 'region': z.region, 'tik': z.tik, 'voters': z.registered,
                           'ballots': z.valid + z.invalid, 'inc': z[col(z, 'ЕДИНАЯ РОССИЯ')]}))
UU = pd.concat(parts, ignore_index=True)
M = pd.read_csv(f'{MAPDIR}/tik_area_map_6elections.csv')
UU = UU.merge(M[['year', 'region', 'tik', 'area_id']], on=['year', 'region', 'tik']).dropna(subset=['area_id'])
UU = UU[(UU.voters > 0) & (UU.ballots > 0)].copy()

# «Целые проценты»: УИК с >= 400 избирателями (шаг процента явки <= 0,25 п.п.); попадание в +-0,1 п.п. от целого.
# При равномерной дробной части ожидается 20%. Для доли власти — то же, от бюллетеней.
big = UU.voters >= 400
tp = UU.ballots / UU.voters * 100; sp = UU.inc / UU.ballots * 100
UU['int_t'] = (np.abs(tp - np.round(tp)) <= 0.1) & big
UU['int_s'] = (np.abs(sp - np.round(sp)) <= 0.1) & (UU.ballots >= 400)
UU['n_big_t'] = big; UU['n_big_s'] = UU.ballots >= 400
UU['n_uik'] = 1
AG = UU.groupby(['year', 'area_id', 'region']).agg(
    voters=('voters', 'sum'), ballots=('ballots', 'sum'), inc=('inc', 'sum'),
    early=('early', lambda s: s.sum(min_count=1)), station=('station', lambda s: s.sum(min_count=1)),
    outside=('outside', lambda s: s.sum(min_count=1)), portable=('portable', lambda s: s.sum(min_count=1)),
    int_t=('int_t', 'sum'), int_s=('int_s', 'sum'), n_big_t=('n_big_t', 'sum'), n_big_s=('n_big_s', 'sum'),
    n_uik=('n_uik', 'sum')).reset_index()
AG.to_csv(f'{OUT}/area_lines6.csv', index=False)
print(AG.groupby('year')[['early', 'station', 'outside', 'portable', 'ballots']].sum().div(AG.groupby('year').voters.sum(), axis=0).mul(100).round(2))
print(AG.groupby('year').apply(lambda d: pd.Series({'int_t%': d.int_t.sum() / d.n_big_t.sum() * 100,
                                                     'int_s%': d.int_s.sum() / d.n_big_s.sum() * 100})).round(2))
