"""Арест Фургала (июль 2020) и выборы в Хабаровском крае: синтетический контроль.

Вход: архивы УИК из github.com/dkobak/elections (2003, 2004, 2007, 2008, 2011, 2012,
2016, 2018, 2020, 2021, 2024, 2026), файлы <год>.csv.zip.
Запуск: python khabarovsk_synth.py <папка с архивами> [<вторая папка>] <папка для результатов>
Нужны pandas, numpy, scipy, matplotlib.
"""
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

*SRC, OUT = sys.argv[1:]
os.makedirs(OUT, exist_ok=True)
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


U = pd.concat([harm(y) for y in sorted(SPEC)], ignore_index=True)
U["region_h"] = U.region.replace(FIX)

# ---------- панель по регионам ----------
V = U[~U.region_h.str.contains(DROP)]
R = V.groupby(["year", "type", "region_h"])[["reg", "valid", "invalid", "power", "ldpr", "kprf"]].sum(min_count=1).reset_index()
R["cast"] = R.valid + R.invalid
R["turnout"] = 100 * R.cast / R.reg
for k in ["power", "ldpr", "kprf"]:
    R[k + "_sh"] = 100 * R[k] / R.cast
R.to_csv(os.path.join(OUT, "region_panel_2003_2026.csv"), index=False)
W = {v: R.pivot(index="region_h", columns="year", values=v) for v in ["turnout", "power_sh", "ldpr_sh", "kprf_sh"]}


# ---------- синтетический контроль ----------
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


VARS = ["power_sh", "ldpr_sh", "kprf_sh", "turnout"]
res, series, pgaps, weights = [], [], [], []
for var in VARS:
    for spec in ["A", "B"]:
        pl = {u: run(var, spec, u) for u in W[var].index}  # край и плацебо по всем регионам
        o = pl[KH]
        g21 = pd.Series({u: p["gap"][2021] for u, p in pl.items()})
        g26 = pd.Series({u: p["gap"][2026] for u, p in pl.items()})
        rm = pd.Series({u: p["rmspe_pre"] for u, p in pl.items()})
        ratio = g21.abs() / rm
        good = rm <= 2 * rm[KH]
        res.append(dict(
            var=var, spec=spec, rmspe_pre=o["rmspe_pre"], gap2016=o["gap"][2016], gap2021=o["gap"][2021],
            gap2026=o["gap"][2026], rank_abs21=int((g21.abs() >= abs(g21[KH])).sum()),
            p_abs21=(g21.abs() >= abs(g21[KH])).mean(), rank_ratio21=int((ratio >= ratio[KH]).sum()),
            p_ratio21=(ratio >= ratio[KH]).mean(), n_goodfit=int(good.sum()),
            rank_abs21_goodfit=int((g21[good].abs() >= abs(g21[KH])).sum()),
            p_abs26=(g26.abs() >= abs(g26[KH])).mean()))
        weights.append(o["w"].rename(f"{var}_{spec}"))
        for y in DUMA:
            series.append(dict(var=var, spec=spec, year=y, actual=W[var].loc[KH, y], synthetic=o["syn"][y], gap=o["gap"][y]))
            pgaps += [dict(var=var, spec=spec, region=u, year=y, gap=p["gap"][y], rmspe_pre=p["rmspe_pre"]) for u, p in pl.items()]
T = pd.DataFrame(res)
S = pd.DataFrame(series)
T.to_csv(os.path.join(OUT, "synth_results.csv"), index=False)
S.to_csv(os.path.join(OUT, "synth_series.csv"), index=False)
pd.DataFrame(pgaps).to_csv(os.path.join(OUT, "placebo_gaps.csv"), index=False)
pd.concat(weights, axis=1).round(4).to_csv(os.path.join(OUT, "synth_weights.csv"))
print(T.round(2).to_string())

# плацебо по времени: «арест» перед 2016 (подгонка по выборам 2003–2012)
rows = []
for var in VARS:
    pl = {u: run(var, "A", u, t0=2016) for u in W[var].index}
    g = pd.Series({u: p["gap"][2016] for u, p in pl.items()})
    rows.append(dict(var=var, gap2016=g[KH], rmspe_pre=pl[KH]["rmspe_pre"], p_abs=(g.abs() >= abs(g[KH])).mean()))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "placebo_in_time_2016.csv"), index=False)
print(pd.DataFrame(rows).round(2).to_string())

# ---------- районы края ----------
K = U[U.region == KH].copy()
K["tikn"] = (K.tik.str.replace(r"^\d+\s*", "", regex=True).str.strip().str.lower().str.replace("ё", "е")
             .str.replace(r"\s*\(оик \d+\)", "", regex=True))
grp = lambda t: "г. Хабаровск" if t.startswith("хабаровск,") else ("г. Комсомольск" if t == "комсомольская городская" else "остальные районы")
K["group"] = K.tikn.map(grp)
K = K[K.year.isin(DUMA[2:])]


def shares(g):
    g = g.copy()
    g["cast"] = g.valid + g.invalid
    g["turnout"] = 100 * g.cast / g.reg
    for k in ["power", "ldpr", "kprf"]:
        g[k] = 100 * g[k] / g.cast
    return g


cols = ["reg", "valid", "invalid", "power", "ldpr", "kprf"]
shares(K.groupby(["year", "group", "tikn"])[cols].sum().reset_index()).to_csv(os.path.join(OUT, "khab_districts.csv"), index=False)
G = shares(K.groupby(["year", "group"])[cols].sum().reset_index())
G.to_csv(os.path.join(OUT, "khab_district_groups.csv"), index=False)
print(G[["year", "group", "reg", "turnout", "power", "ldpr", "kprf"]].round(1).to_string())

# ---------- рисунок ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
ACC = "#b5532a"
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, (v, t) in zip(axs, [("power_sh", "«Единая Россия»"), ("ldpr_sh", "ЛДПР")]):
    a = S[(S["var"] == v) & (S.spec == "A")]
    b = S[(S["var"] == v) & (S.spec == "B")]
    ax.plot(a.year, a.synthetic, color=ACC, marker="s", ms=3.5, lw=1.2, label="синтетический край, вариант A")
    ax.plot(b.year, b.synthetic, color=ACC, marker="^", ms=3.5, lw=1.2, ls="--",
            label="синтетический край, вариант B (с голосованием 2020)")
    ax.plot(a.year, a.actual, color="black", marker="o", ms=4, lw=1.8, label="Хабаровский край")
    ax.axvline(2020.5, color="#6B6B6B", lw=0.8, ls=":")
    ax.set_xticks(DUMA)
    ax.set_xlabel("Год выборов в Государственную думу")
    ax.set_ylabel(f"Доля голосов за {t}, %")
    ax.margins(0.06)
axs[0].annotate("арест Фургала,\nиюль 2020", (2020.5, axs[0].get_ylim()[1]), xytext=(-4, -2),
                textcoords="offset points", ha="right", va="top", fontsize=7, color="#6B6B6B")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_synth.png"))
