"""Шесть выборов (Госдума 2011/2016/2021/2026, президент 2018/2024): УИК -> район, голоса за власть,
разложение бюллетеней по Шпилькину. Выход: area_shpilkin6.csv (год x район).
Запуск: python build_shpilkin6.py <папка_project-files> <папка_вывода>"""
import sys, os, re, zipfile
import numpy as np, pandas as pd

PF, OUT = sys.argv[1], sys.argv[2]
REG = {'Кемеровская область': 'Кемеровская область - Кузбасс'}
areas = pd.read_csv(f'{PF}/analysis_svo/v2/svo_areas_2016_2026.csv')
AREAS = set(areas.loc[areas.in_all_years == True, 'area_id'])

U = pd.read_parquet(f'{PF}/data/elections_uik_2011_2021.parquet')
U = U[U.is_deg != True]
z = pd.read_csv(zipfile.ZipFile(f'{PF}/data/raw/2026.csv.zip').open('2026.csv'))
r18 = pd.read_csv(zipfile.ZipFile(f'{PF}/data/raw/2018.csv.zip').open('2018.csv'))
r24 = pd.read_csv(zipfile.ZipFile(f'{PF}/data/raw/2024.csv.zip').open('2024.csv'))
col = lambda d, p: [c for c in d.columns if p in c][0]
num = lambda s: s.astype(str).str.extract(r'(\d+)')[0]

def raw(d, y):  # колонки Кобака: 3 избиратели, 11 недейств., 12 действ.
    c = d.columns
    return pd.DataFrame({'year': y, 'region': d.region.replace(REG), 'tik': d.tik, 'num': num(d.uik),
                         'voters': d[c[3]], 'ballots': d[c[11]] + d[c[12]], 'inc': d[col(d, 'Путин')]})

UU = pd.concat([
    pd.DataFrame({'year': U.year, 'region': U.region, 'tik': U.tik, 'num': num(U.uik_num), 'voters': U.voters_registered,
                  'ballots': U.valid + U.invalid, 'inc': U.er_votes}),
    pd.DataFrame({'year': 2026, 'region': z.region, 'tik': z.tik, 'num': num(z.uik_num), 'voters': z.registered,
                  'ballots': z.valid + z.invalid, 'inc': z[col(z, 'ЕДИНАЯ РОССИЯ')]}),
    raw(r18, 2018), raw(r24, 2024)], ignore_index=True)

# --- ТИК -> район. 2016/2021/2026: готовая сшивка; 2011/2018/2024: большинство номеров УИК, иначе название
X = pd.read_csv(f'{PF}/analysis_svo/v2/tik_crosswalk_2016_2026.csv').merge(
    pd.read_csv(f'{PF}/analysis_svo/v2/svo_unit_to_area.csv'), on='unit_id')
X = X[X.area_id.isin(AREAS)]
ref = UU[UU.year.isin([2016, 2021, 2026])].merge(X[['year', 'region', 'tik', 'area_id']], on=['year', 'region', 'tik'])

def norm(t):
    t = str(t).lower().replace('ё', 'е'); t = re.sub(r'^\d+\s+', '', t)
    t = re.sub(r'территориальная избирательная комиссия|тик', '', t)
    return re.sub(r'[^а-я0-9]+', ' ', t).strip()
X['nt'] = X.tik.map(norm)
name_map = X.groupby(['region', 'nt']).area_id.agg(lambda s: s.iloc[0] if s.nunique() == 1 else np.nan).dropna().rename('a_name')
REFY = {2011: [2016], 2018: [2016, 2021], 2024: [2021, 2026]}
maps = [X[['year', 'region', 'tik', 'area_id']].assign(rule='crosswalk')]
for y, ry in REFY.items():
    r = ref[ref.year.isin(ry)].groupby(['region', 'num']).area_id.agg(lambda s: s.mode().iloc[0]).rename('a_num')
    t = UU[UU.year == y].merge(r, on=['region', 'num'], how='left')
    rows = []
    for (reg, tik), d in t.groupby(['region', 'tik']):
        m = d.dropna(subset=['a_num']); tot = max(d.voters.sum(), 1)
        if len(m):
            vs = m.groupby('a_num').voters.sum(); rows.append((reg, tik, vs.idxmax(), m.voters.sum() / tot, vs.max() / max(vs.sum(), 1)))
        else:
            rows.append((reg, tik, np.nan, 0, 0))
    tm = pd.DataFrame(rows, columns=['region', 'tik', 'a', 'cov', 'share'])
    tm['nt'] = tm.tik.map(norm); tm = tm.merge(name_map.reset_index(), on=['region', 'nt'], how='left')
    ok = (tm['cov'] >= 0.5) & (tm.share >= 0.7)
    tm['area_id'] = np.where(ok, tm.a, tm.a_name); tm['rule'] = np.where(ok, 'uik_numbers', np.where(tm.a_name.notna(), 'name', 'none'))
    maps.append(tm[['region', 'tik', 'area_id', 'rule']].assign(year=y))
M = pd.concat(maps).drop_duplicates(['year', 'region', 'tik'])
M.to_csv(f'{OUT}/tik_area_map_6elections.csv', index=False)
UU = UU.merge(M[['year', 'region', 'tik', 'area_id']], on=['year', 'region', 'tik'], how='left')
UU = UU[(UU.voters > 0) & (UU.ballots > 0)].copy()

# --- Шпилькин
def wq(x, w, q):
    o = np.argsort(x.values); cw = np.cumsum(w.values[o]); return x.values[o][np.searchsorted(cw, q * cw[-1])]
UU['t'] = UU.ballots / UU.voters; UU['s'] = UU.inc / UU.ballots
R = []
for (y, r), g in UU.groupby(['year', 'region']):
    e25 = wq(g.s, g.voters, 0.25); c = g[g.s <= e25]; t0 = wq(c.t, c.voters, 0.5)       # опорная явка, как в analysis_svo
    t25 = wq(g.t, g.voters, 0.25); k = g[g.t <= t25]; s0 = k.inc.sum() / k.ballots.sum()  # доля власти в ядре низкой явки
    R.append((y, r, t0, s0))
UU = UU.merge(pd.DataFrame(R, columns=['year', 'region', 't0', 's0']), on=['year', 'region'])
UU['exc_t'] = np.clip(UU.ballots - UU.t0 * UU.voters, 0, None)          # избыток по явке
UU['gen_s'] = np.minimum(UU.ballots, (UU.ballots - UU.inc) / (1 - UU.s0))  # «честные» = голоса не за власть / (1 - s0)
UU['exc_s'] = UU.ballots - UU.gen_s
UU['other'] = UU.ballots - UU.inc
AG = UU.dropna(subset=['area_id']).groupby(['year', 'area_id', 'region'])[
    ['voters', 'ballots', 'inc', 'other', 'exc_t', 'exc_s', 'gen_s']].sum().reset_index()
AG.to_csv(f'{OUT}/area_shpilkin6.csv', index=False)
print(AG.groupby('year').apply(lambda d: pd.Series({'areas': d.area_id.nunique(), 'inc%': d.inc.sum() / d.ballots.sum() * 100,
      'exc_t%': d.exc_t.sum() / d.ballots.sum() * 100, 'exc_s%': d.exc_s.sum() / d.ballots.sum() * 100})).round(1))
