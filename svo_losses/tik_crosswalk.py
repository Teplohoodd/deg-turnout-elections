"""Сшивка ТИК 2016 -> 2021 -> 2026 в стабильные единицы.

Запуск: python tik_crosswalk.py <папка_данных> <папка_вывода>
<папка_данных> содержит elections_uik_2011_2021.csv.gz и raw/2026.csv.zip (data/ репозитория).

Связь между ТИК соседних выборов проводится, если (по порядку):
  name  — совпадают основы редких в регионе слов названия (Жаккар >= 0.6), номера ТИК в названии не противоречат;
  sub   — составное имя 2026 («Балахтинско-Новоселовского округа») содержит все слова имени предыдущей ТИК;
  num   — названия состоят только из номера («ТИК №49»), номера равны;
  uik   — у ТИК нет связи по имени, регион без перенумерации УИК, >=50% избирателей в обе стороны на тех же номерах УИК;
  short — оставшиеся без связи: единственный кандидат с общей 5-буквенной основой (Балашихинская <-> Балашиха);
  uik_fallback — оставшиеся без связи: взаимное перекрытие УИК >= 50% в любом регионе.
Правила name/sub/short запрещены между ТИК разных городов («Челябинск, Ленинская» и «Магнитогорск, Ленинская»;
«Октябрьская» района и «Орск, Октябрьская»). Стабильная единица = компонента связности.
"""
import pandas as pd, numpy as np, zipfile, re, sys, os
from collections import Counter

DATA, OUT = sys.argv[1], sys.argv[2]
full = pd.read_csv(os.path.join(DATA, 'elections_uik_2011_2021.csv.gz'), low_memory=False)
z = pd.read_csv(zipfile.ZipFile(os.path.join(DATA, 'raw', '2026.csv.zip')).open('2026.csv'))
er = [c for c in z.columns if 'ЕДИНАЯ РОССИЯ' in c][0]; kp = [c for c in z.columns if c.startswith('КПРФ')][0]
z = z.rename(columns={er: 'er_votes', kp: 'kprf_votes', 'registered': 'voters_registered'}); z['year'] = 2026
cols = ['year', 'region', 'tik', 'uik_num', 'voters_registered', 'er_votes', 'kprf_votes', 'valid', 'invalid']
U = pd.concat([full[(full.year.isin([2016, 2021])) & (full.is_deg != True)][cols],
               z[z.region != 'Иностранные участки'][cols]], ignore_index=True)
U['node'] = U.year.astype(str) + '|' + U.region + '|' + U.tik.astype(str)
tot = {y: U[U.year == y].groupby('node').voters_registered.sum() for y in (2016, 2021, 2026)}

# --- доля избирателей, чьи номера УИК указывают на ТИК с тем же названием (проверка перенумерации)
def norm(t):
    t = str(t).lower().replace('ё', 'е'); t = re.sub(r'^\d+\s+', '', t)
    t = re.sub(r'территориальная избирательная комиссия|тик|№|район(ная)?|городск(ая|ой)|муниципальн(ая|ого|ый)|округ(а)?|окружная', '', t)
    return re.sub(r'[^а-яa-z0-9]', '', t)
U['tn'] = U.tik.map(norm)
cons = {}
for y1, y2 in ((2016, 2021), (2021, 2026)):
    m = U[U.year == y2][['region', 'uik_num', 'tn', 'voters_registered']].merge(
        U[U.year == y1][['region', 'uik_num', 'tn']], on=['region', 'uik_num'], how='left', suffixes=('', '_p'))
    m['ok'] = (m.tn == m.tn_p) * m.voters_registered
    cons[y2] = m.groupby('region').ok.sum() / m.groupby('region').voters_registered.sum()

# --- токены названий
GEN = set('терри избир комис район округ муниц облас респу краят автон сельс посел закры админ образ край краев'.split())
END = re.compile(r'(ского|скому|ская|ской|ский|ское|ских|ск|ого|ому|ему|ая|ой|ий|ый|ое|ом|ы|а|я|и|е|у)$')
def stem(w):
    s = END.sub('', w); return (s if len(s) >= 4 else w)[:9]
def clean(t, year):
    t = str(t).lower().replace('ё', 'е').replace('c', 'с')
    return re.sub(r'^\d+\s+', '', t) if year == 2016 else t
def toks(t, region, year):
    t = re.sub(r'\(.*?\)', '', clean(t, year))
    nums = frozenset('n' + x for x in re.findall(r'\d+', t))
    words = re.findall(r'[а-я]+', t)
    rw = {stem(w) for w in re.findall(r'[а-я]+', region.lower())}
    city = any(w in ('города', 'город', 'г', 'го', 'городская', 'городской', 'городского') for w in words)
    base = {stem(w) for w in words if len(w) >= 2 and w[:5] not in GEN and not w.startswith('город')
            and w not in ('по', 'ул', 'тик', 'зато', 'поселок', 'пос', 'рп', 'пгт', 'часть', 'н')}
    if base - rw: base = base - rw
    return frozenset(base), nums, city
def city_part(t, year):
    t = clean(t, year)
    m = re.match(r'^\s*([а-я\-\s]+?)\s*,', t)
    w = None
    if m and m.group(1).split(): w = m.group(1).split()[-1]
    else:
        m = re.search(r'(?:\bг\.\s*|\bгорода\s+|\bгород\s+)([а-я\-]+)', t)
        if m: w = m.group(1)
    return re.sub(r'(а|я|ы|и|е|у|ом|ой)$', '', w) if w else None

nodes = U.drop_duplicates('node')[['year', 'region', 'tik', 'node']].copy()
nodes['v'] = nodes.node.map(U.groupby('node').voters_registered.sum())
nodes['tk_raw'] = [toks(t, r, y) for t, r, y in zip(nodes.tik, nodes.region, nodes.year)]
cnt = {k: Counter(t for b, _, _ in g.tk_raw for t in b) for k, g in nodes.groupby(['year', 'region'])}
nodes['tk'] = [((frozenset(t for t in b if cnt[(y, r)][t] <= 2) or b), u, c) for y, r, (b, u, c) in zip(nodes.year, nodes.region, nodes.tk_raw)]
CITY = dict(zip(nodes.node, [city_part(t, y) for t, y in zip(nodes.tik, nodes.year)]))
RAW = {n: set(re.findall(r'[а-я]+', clean(t, y))) for n, t, y in zip(nodes.node, nodes.tik, nodes.year)}
TK = dict(zip(nodes.node, nodes.tk)); TKR = dict(zip(nodes.node, nodes.tk_raw))

def city_ok(n1, n2):
    c1, c2 = CITY[n1], CITY[n2]
    if c1 and c2: return c1.startswith(c2) or c2.startswith(c1)
    if c1 or c2:
        c = c1 or c2; other = RAW[n2 if c1 else n1]
        return any(w.startswith(c[:5]) or c.startswith(w[:5]) for w in other if len(w) >= 3)
    return True

parent = {}
def f(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def un(a, b): parent[f(a)] = f(b)
for n in nodes.node: f(n)

def overlaps(y1, y2):
    m = U[U.year == y2][['region', 'uik_num', 'node', 'voters_registered']].merge(
        U[U.year == y1][['region', 'uik_num', 'node']], on=['region', 'uik_num'], suffixes=('2', '1'))
    o = m.groupby(['node2', 'node1']).voters_registered.sum().reset_index()
    o['sh2'] = o.voters_registered / o.node2.map(tot[y2]); o['sh1'] = o.voters_registered / o.node1.map(tot[y1])
    return o

links = []
for y1, y2 in ((2016, 2021), (2021, 2026)):
    o = overlaps(y1, y2); ov = {(a, b): (s2, s1) for a, b, s2, s1 in zip(o.node2, o.node1, o.sh2, o.sh1)}
    for r, g2 in nodes[nodes.year == y2].groupby('region'):
        g1 = nodes[(nodes.year == y1) & (nodes.region == r)]
        df = Counter(t for b, _, _ in g1.tk_raw for t in b)
        cr = cons[y2].get(r, 0)
        for n2 in g2.node:
            b2, u2, c2 = TK[n2]; hit = False
            for n1 in g1.node:
                b1, u1, c1 = TK[n1]; rule = None
                if not city_ok(n1, n2): continue
                if b1 or b2:
                    j = len(b1 & b2) / len(b1 | b2); numok = not (u1 and u2) or bool(u1 & u2)
                    if j >= 0.6 and numok: rule = 'name'
                    elif len(b2) >= 2 and b1 and b1 <= b2 and all(df[t] <= 1 for t in b1) and not c1: rule = 'sub'
                elif u1 and u1 == u2: rule = 'num'
                if rule: un(n1, n2); links.append((n1, n2, rule)); hit = True
            if not hit and cr >= 0.7:
                for n1 in g1.node:
                    s2, s1 = ov.get((n2, n1), (0, 0))
                    if s2 >= 0.5 and s1 >= 0.5: un(n1, n2); links.append((n1, n2, 'uik'))
    # добивка
    L = pd.DataFrame(links, columns=['n1', 'n2', 'rule'])
    pair = L[L.n2.str.startswith(str(y2)) & L.n1.str.startswith(str(y1))]
    un2 = [n for n in nodes[nodes.year == y2].node if n not in set(pair.n2)]
    un1 = [n for n in nodes[nodes.year == y1].node if n not in set(pair.n1)]
    done = set()
    for n2 in un2:
        r = n2.split('|')[1]; s2 = {t[:5] for t in TKR[n2][0]}
        c = [n1 for n1 in un1 if n1.split('|')[1] == r and s2 & {t[:5] for t in TKR[n1][0]} and city_ok(n1, n2)]
        if len(c) == 1: un(c[0], n2); links.append((c[0], n2, 'short')); done.add(n2)
    oo = o[o.node2.isin(set(un2) - done) & (o.sh2 >= 0.5) & (o.sh1 >= 0.5)]
    for a, b in zip(oo.node1, oo.node2): un(a, b); links.append((a, b, 'uik_fallback'))

L = pd.DataFrame(links, columns=['n1', 'n2', 'rule'])
nodes['unit'] = nodes.node.map(f)
uid = {u: i + 1 for i, u in enumerate(sorted(nodes.unit.unique()))}
nodes['unit_id'] = nodes.unit.map(uid)
U['unit_id'] = U.node.map(dict(zip(nodes.node, nodes.unit_id)))
agg = U.groupby(['unit_id', 'year']).agg(region=('region', 'first'), n_tik=('node', 'nunique'), n_uik=('uik_num', 'size'),
      voters=('voters_registered', 'sum'), valid=('valid', 'sum'), invalid=('invalid', 'sum'), er=('er_votes', 'sum'), kprf=('kprf_votes', 'sum')).reset_index()
agg['ballots'] = agg.valid + agg.invalid; agg['turnout'] = agg.ballots / agg.voters; agg['er_share'] = agg.er / agg.ballots
agg['in_all_years'] = agg.unit_id.map(nodes.groupby('unit_id').year.nunique() == 3)
os.makedirs(OUT, exist_ok=True)
agg.to_csv(os.path.join(OUT, 'tik_units_elections_2016_2021_2026.csv'), index=False)
nodes[['unit_id', 'year', 'region', 'tik', 'v']].rename(columns={'v': 'voters'}).sort_values(['region', 'unit_id', 'year']).to_csv(
    os.path.join(OUT, 'tik_crosswalk_2016_2026.csv'), index=False)
L.to_csv(os.path.join(OUT, 'tik_links_2016_2026.csv'), index=False)

cu = nodes.groupby('unit_id').agg(ny=('year', 'nunique'), nt=('node', 'nunique'), v=('v', 'sum'))
print('единиц', len(cu), '| во всех трёх годах', (cu.ny == 3).sum(), '| доля избирателей %.3f' % (cu[cu.ny == 3].v.sum() / cu.v.sum()))
print('ТИК на единицу:', cu[cu.ny == 3].nt.value_counts().sort_index().to_dict())
print('правила:', L.rule.value_counts().to_dict())
multi = [(u, sorted(set(g.tik))[:6]) for u, g in nodes.groupby('unit_id') if len({c[:4] for c in map(CITY.get, g.node) if c}) > 1]
print('единиц с ТИК разных городов:', len(multi))
for x in multi[:10]: print('  ', x)
