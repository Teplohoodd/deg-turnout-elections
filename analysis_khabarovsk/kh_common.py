"""Общие функции: чтение архивов УИК, панель по регионам, синтетический контроль."""
import os
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SRC = []  # папки с архивами, задаёт вызывающий скрипт
KH = "Хабаровский край"
DUMA = [2003, 2007, 2011, 2016, 2021, 2026]
PRES = [2004, 2008, 2012, 2018, 2024]

# год: (тип, власть, ЛДПР, КПРФ) — шаблоны названий колонок
SPEC = {
    2003: ("duma", ["Политическая партия \"Единая Россия\""], ["ЛДПР"], ["КПРФ"]),
    2007: ("duma", ["ЕДИНАЯ РОССИЯ"], ["Либерально"], ["Коммунистическая партия Российской"]),
    2011: ("duma", ["ЕДИНАЯ РОССИЯ"], ["ЛДПР|Либерально"], ["Коммунистическая партия Российской"]),
    2016: ("duma", ["ЕДИНАЯ РОССИЯ"], ["ЛДПР|Либерально"], ["КОММУНИСТИЧЕСКАЯ ПАРТИЯ РОССИЙСКОЙ"]),
    2021: ("duma", ["ЕДИНАЯ РОССИЯ"], ["ЛДПР"], ["КОММУНИСТИЧЕСКАЯ ПАРТИЯ РОССИЙСКОЙ"]),
    2026: ("duma", ["ЕДИНАЯ РОС"], ["ЛДПР"], ["^КПРФ"]),
    2004: ("pres", ["Путин"], ["Малышкин"], ["Харитонов"]),
    2008: ("pres", ["Медведев"], ["Жириновский"], ["Зюганов"]),
    2012: ("pres", ["Путин"], ["Жириновский"], ["Зюганов"]),
    2018: ("pres", ["Путин"], ["Жириновский"], ["Грудинин"]),
    2024: ("pres", ["Путин"], ["Слуцкий"], ["Харитонов"]),
    2020: ("ref", ["^ДА"], None, None),
}
FIX = {
    "Город Москва": "город Москва", "Город Санкт-Петербург": "город Санкт-Петербург",
    "Кемеровская область": "Кемеровская область - Кузбасс",
    "Агинский Бурятский автономный округ": "Забайкальский край", "Читинская область": "Забайкальский край",
    "Камчатская область": "Камчатский край", "Корякский автономный округ": "Камчатский край",
    "Коми-Пермяцкий автономный округ": "Пермский край", "Пермская область": "Пермский край",
    "Таймырский (Долгано-Ненецкий) автономный округ": "Красноярский край",
    "Эвенкийский автономный округ": "Красноярский край",
    "Усть-Ордынский Бурятский автономный округ": "Иркутская область",
    "Ханты-Мансийский автономный округ": "Ханты-Мансийский автономный округ - Югра",
}
DROP = "Байконур|за пределами|Зарубеж|Иностранные|Донецкая|Луганская|Запорожская|Херсонская|Крым|Севастополь"


def load(y):
    for s in SRC:
        p = os.path.join(s, f"{y}.csv.zip")
        if os.path.exists(p):
            with zipfile.ZipFile(p) as z:
                return pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    raise FileNotFoundError(y)


def col(d, *pats, exclude=None):
    out = [c for c in d.columns if all(re.search(p, c, re.I) for p in pats)
           and not (exclude and re.search(exclude, c, re.I))]
    assert len(out) == 1, (pats, out)
    return out[0]


def harm(y):
    d = load(y)
    typ, pw, ld, kp = SPEC[y]
    o = pd.DataFrame({"year": y, "type": typ, "region": d["region"].astype(str), "tik": d["tik"].astype(str)})
    if y == 2026:
        o["reg"], o["valid"], o["invalid"] = d["registered"], d["valid"], d["invalid"]
    elif y == 2020:
        o["reg"] = d[col(d, "включенных в сп")]
        o["invalid"] = d[col(d, "недействительных")]
        o["valid"] = d["ДА"] + d["НЕТ"]
    else:
        o["reg"] = d[col(d, "^Число избирателей, (вн|вк)")]
        o["invalid"] = d[col(d, "^Число недействительных")]
        o["valid"] = d[col(d, "^Число действительных")]
    o["power"] = d[col(d, *pw)]
    o["ldpr"] = d[col(d, *ld)] if ld else np.nan
    o["kprf"] = d[col(d, *kp, exclude="коммунисты россии|КОММУНИСТЫ")] if kp else np.nan
    return o




def load_all():
    U = pd.concat([harm(y) for y in sorted(SPEC)], ignore_index=True)
    U["region_h"] = U.region.replace(FIX)
    return U


W = {}  # исход -> таблица регион x год, задаёт вызывающий скрипт


def synth(X1, X0):
    n = X0.shape[1]
    f = lambda w: ((X1 - X0 @ w) ** 2).sum()
    g = lambda w: -2 * X0.T @ (X1 - X0 @ w)
    r = minimize(f, np.full(n, 1 / n), jac=g, method="SLSQP", bounds=[(0, 1)] * n,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                 options={"maxiter": 2000, "ftol": 1e-12})
    return r.x


def predictors(var, spec, t0):
    """A: исход на всех выборах до t0 и явка на думских; B: A + явка и доля «да» 1 июля 2020."""
    cols = [W[var][y].rename(f"{var}{y}") for y in DUMA + PRES if y < t0]
    if var != "turnout":
        cols += [W["turnout"][y].rename(f"t{y}") for y in DUMA if y < t0]
    if spec == "B":
        cols += [W["turnout"][2020].rename("t2020"), W["power_sh"][2020].rename("yes2020")]
    X = pd.concat(cols, axis=1)
    return (X - X.mean()) / X.std()


def run(var, spec, unit, t0=2021):
    X = predictors(var, spec, t0)
    donors = [r for r in X.index if r != unit]
    w = synth(X.loc[unit].values, X.loc[donors].values.T)
    Y = W[var][DUMA]
    syn = Y.loc[donors].T @ w
    gap = Y.loc[unit] - syn
    pre = [y for y in DUMA if y < t0]
    return dict(w=pd.Series(w, donors), gap=gap, syn=syn, rmspe_pre=np.sqrt((gap[pre] ** 2).mean()))
