"""Хабаровский край после ареста Фургала: проверки v2.

1) Очистка голосов по Шпилькину в каждом регионе и синтетический контроль на очищенных долях.
2) Районы (ТИК) края против районов Приморья, Амурской области и ЕАО, в том числе приграничных.

Запуск: python khabarovsk_clean_border.py <папка с архивами> [<вторая папка>] <папка для результатов>
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kh_common as kc
from kh_common import DROP, DUMA, KH, run

*SRC, OUT = sys.argv[1:]
os.makedirs(OUT, exist_ok=True)
kc.SRC[:] = SRC
U = kc.load_all()


# ---------- 1. очистка по Шпилькину ----------
def wq(x, w, q):
    """Взвешенный квантиль."""
    o = np.argsort(x.values)
    cw = np.cumsum(w.values[o])
    return x.values[o][np.searchsorted(cw, q * cw[-1])]


UU = U[(~U.region_h.str.contains(DROP)) & (U.reg > 0) & ((U.valid + U.invalid) > 0)].copy()
UU["cast"] = UU.valid + UU.invalid
UU["t"] = UU.cast / UU.reg
rows = []
for (y, r), g in UU.groupby(["year", "region_h"]):
    k = g[g.t <= wq(g.t, g.reg, 0.25)]          # ядро: четверть избирателей на участках с самой низкой явкой
    s0 = k.power.sum() / k.cast.sum()           # доля власти в ядре
    gen = np.minimum(g.cast, (g.cast - g.power) / (1 - s0)).sum()  # «честные» бюллетени
    rows.append(dict(year=y, region_h=r, power_official=100 * g.power.sum() / g.cast.sum(),
                     turnout_official=100 * g.cast.sum() / g.reg.sum(), s0=100 * s0,
                     turnout_clean=100 * gen / g.reg.sum(), excess_sh=100 * (g.cast.sum() - gen) / g.cast.sum(),
                     ldpr_core=100 * k.ldpr.sum() / k.cast.sum(), kprf_core=100 * k.kprf.sum() / k.cast.sum()))
C = pd.DataFrame(rows)
C.to_csv(os.path.join(OUT, "region_shpilkin_2003_2026.csv"), index=False)
print(C[C.region_h == KH].round(1).to_string())

piv = lambda v: C.pivot(index="region_h", columns="year", values=v)
W = kc.W
W.clear()
W.update({"power_sh": piv("s0"), "ldpr_sh": piv("ldpr_core"), "kprf_sh": piv("kprf_core"), "turnout": piv("turnout_clean")})
res, ser = [], []
for var in ["power_sh", "ldpr_sh", "kprf_sh", "turnout"]:
    for spec in ["A", "B"]:
        pl = {u: run(var, spec, u) for u in W[var].index}
        o = pl[KH]
        g21 = pd.Series({u: p["gap"][2021] for u, p in pl.items()})
        g26 = pd.Series({u: p["gap"][2026] for u, p in pl.items()})
        rm = pd.Series({u: p["rmspe_pre"] for u, p in pl.items()})
        good = rm <= 2 * rm[KH]
        res.append(dict(
            var=var, spec=spec, rmspe_pre=o["rmspe_pre"], gap2016=o["gap"][2016], gap2021=o["gap"][2021],
            gap2026=o["gap"][2026], rank_abs21=int((g21.abs() >= abs(g21[KH])).sum()),
            p_abs21=(g21.abs() >= abs(g21[KH])).mean(), n_goodfit=int(good.sum()),
            rank_abs21_goodfit=int((g21[good].abs() >= abs(g21[KH])).sum()),
            rank_abs26=int((g26.abs() >= abs(g26[KH])).sum()), p_abs26=(g26.abs() >= abs(g26[KH])).mean()))
        ser += [dict(var=var, spec=spec, year=y, actual=W[var].loc[KH, y], synthetic=o["syn"][y], gap=o["gap"][y]) for y in DUMA]
TC = pd.DataFrame(res)
TC.to_csv(os.path.join(OUT, "synth_results_clean.csv"), index=False)
pd.DataFrame(ser).to_csv(os.path.join(OUT, "synth_series_clean.csv"), index=False)
print(TC.round(2).to_string())

# ---------- 2. районы края и соседей ----------
NB = ["Приморский край", "Амурская область", "Еврейская автономная область", KH]
CITY = {"белогорск": "белогор", "благовещенск": "благовещен", "зея": "зей", "райчихинск": "райчихин",
        "свободный": "свободнен", "тында": "тындин", "шимановск": "шиманов"}
HOM = {"дальнереченская", "партизанская", "спасская"}  # в Приморье есть и город, и район с таким названием


def nt(t):
    t = str(t).lower().replace("ё", "е")
    t = re.sub(r"^\d+\s*", "", t)
    t = re.sub(r"\s*\(оик \d+\)", "", t)
    t = re.sub(r"территориальная избирательная комиссия|тик", "", t)
    return re.sub(r"[^а-я0-9]+", " ", t).strip()


def key(region, t):
    """Единое имя района через годы (ТИК переименовывали)."""
    if region == "Амурская область":
        if "прогресс" in t:
            return "прогресс"
        if "циолковский" in t or "углегорская" in t:
            return "циолковский"
        if t.startswith("города "):
            return CITY[t.split()[1]] + "|city"
        st = re.sub(r"(ская|ского|ский)$", "", t.split()[0])
        return st + ("|city" if t.endswith(" городская") else "")
    if region == "Приморский край":
        if t.startswith("владивосток"):
            return "владивосток"
        if t == "спасск дальненская":
            return "спасская|city"
        base = t.replace(" городская", "")
        return base + "|city" if (base in HOM and t.endswith("городская")) else base
    return t


N = U[U.region.isin(NB) & U.year.isin([2011, 2016, 2021, 2026])].copy()
N["key"] = [key(r, nt(t)) for r, t in zip(N.region, N.tik)]
A = N.groupby(["region", "key", "year"])[["reg", "valid", "invalid", "power", "ldpr", "kprf"]].sum().reset_index()
A["cast"] = A.valid + A.invalid
A["turnout"] = 100 * A.cast / A.reg
for k in ["power", "ldpr", "kprf"]:
    A[k + "_sh"] = 100 * A[k] / A.cast
cnt = A.groupby(["region", "key"]).year.nunique().rename("ny").reset_index()
A = A.merge(cnt)
A = A[A.ny == 4]  # районы, которые есть во все четыре года

# приграничные районы: выбраны вручную по карте
BORDER = {
    KH: ["бикинская", "лазовская", "хабаровская", "амурская", "верхнебуреинская", "осипенковская", "тугуро чумиканская"],
    "Приморский край": ["пожарская", "красноармейская", "тернейская"],
    "Еврейская автономная область": ["смидовичская", "облученская"],
    "Амурская область": ["архарин", "бурей", "селемджин", "зей"],
}
A["border"] = [k in BORDER[r] for r, k in zip(A.region, A.key)]
assert A[A.border].groupby("region").key.nunique().to_dict() == {r: len(v) for r, v in BORDER.items()}
A["side"] = np.where(A.region == KH, "край", "соседи")
A.to_csv(os.path.join(OUT, "district_panel_neighbours.csv"), index=False)


def agg(d):
    g = d.groupby("year")[["reg", "cast", "power", "ldpr", "kprf"]].sum()
    return pd.DataFrame({"er": 100 * g.power / g.cast, "ldpr": 100 * g.ldpr / g.cast, "kprf": 100 * g.kprf / g.cast,
                         "turnout": 100 * g.cast / g.reg, "voters_k": g.reg / 1000})


out = []
for nm, d in [("край, все районы", A[A.side == "край"]), ("соседи, все районы", A[A.side == "соседи"]),
              ("край, приграничные", A[(A.side == "край") & A.border]),
              ("соседи, приграничные", A[(A.side == "соседи") & A.border]),
              ("Приморский край", A[A.region == "Приморский край"]), ("Амурская область", A[A.region == "Амурская область"]),
              ("Еврейская АО", A[A.region == "Еврейская автономная область"])]:
    a = agg(d)
    a.insert(0, "group", nm)
    out.append(a.reset_index())
GG = pd.concat(out)
GG.to_csv(os.path.join(OUT, "district_groups_neighbours.csv"), index=False)
print(GG.round(1).to_string())

P = GG.pivot(index="group", columns="year")
dd = []
for v in ["er", "ldpr", "kprf", "turnout"]:
    for a, b in [(2011, 2016), (2016, 2021), (2021, 2026), (2016, 2026)]:
        d = P[v][b] - P[v][a]
        dd.append(dict(outcome=v, period=f"{a}-{b}", did_all=d["край, все районы"] - d["соседи, все районы"],
                       did_border=d["край, приграничные"] - d["соседи, приграничные"]))
DD = pd.DataFrame(dd)
DD.to_csv(os.path.join(OUT, "district_did.csv"), index=False)
print(DD.round(1).to_string())

D = A.pivot(index=["region", "key", "side", "border"], columns="year", values="power_sh")
D["d1116"], D["d1621"], D["d2126"] = D[2016] - D[2011], D[2021] - D[2016], D[2026] - D[2021]
D = D.reset_index()
D.to_csv(os.path.join(OUT, "district_changes_er.csv"), index=False)
tests = []
for c in ["d1116", "d1621", "d2126"]:
    for lab, m in [("все", slice(None)), ("приграничные", D.border)]:
        s = D[m] if lab != "все" else D
        k, n = s[s.side == "край"][c], s[s.side == "соседи"][c]
        tests.append(dict(period=c, sample=lab, n_khab=len(k), n_neigh=len(n), median_khab=k.median(), median_neigh=n.median(),
                          share_neigh_below_khab_median=(n <= k.median()).mean(), mannwhitney_p=mannwhitneyu(k, n).pvalue))
TS = pd.DataFrame(tests)
TS.to_csv(os.path.join(OUT, "district_tests.csv"), index=False)
print(TS.round(4).to_string())

# ---------- рисунок: изменения ЕР по районам ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
ACC = "#b5532a"
rng = np.random.default_rng(42)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (c, t) in zip(axs, [("d1116", "2011→2016, до ареста (плацебо)"), ("d1621", "2016→2021, после ареста")]):
    for i, (side, colr) in enumerate([("соседи", "#6B6B6B"), ("край", ACC)]):
        s = D[D.side == side]
        x = i + rng.uniform(-0.13, 0.13, len(s))
        ax.scatter(x[~s.border.values], s[c][~s.border], s=14, facecolors="none", edgecolors=colr, linewidths=0.8)
        ax.scatter(x[s.border.values], s[c][s.border], s=14, color=colr)
        ax.hlines(s[c].median(), i - 0.25, i + 0.25, color="black", lw=1.6)
    ax.axhline(0, color="#6B6B6B", lw=0.6, ls=":")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["районы Приморья,\nАмурской области и ЕАО", "районы\nХабаровского края"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_xlabel(t)
axs[0].set_ylabel("Изменение доли голосов\nза «Единую Россию», п.п.")
axs[1].scatter([], [], s=14, color="black", label="приграничный район")
axs[1].scatter([], [], s=14, facecolors="none", edgecolors="black", linewidths=0.8, label="остальные районы")
axs[1].plot([], [], color="black", lw=1.6, label="медиана")
axs[1].legend(loc="upper right", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_districts.png"))
