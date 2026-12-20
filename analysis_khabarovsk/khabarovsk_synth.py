"""Арест Фургала (июль 2020) и выборы в Хабаровском крае: синтетический контроль.

Вход: архивы УИК из github.com/dkobak/elections (2003, 2004, 2007, 2008, 2011, 2012,
2016, 2018, 2020, 2021, 2024, 2026), файлы <год>.csv.zip.
Запуск: python khabarovsk_synth.py <папка с архивами> [<вторая папка>] <папка для результатов>
Нужны pandas, numpy, scipy, matplotlib.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kh_common as kc
from kh_common import DROP, DUMA, KH, run

*SRC, OUT = sys.argv[1:]
os.makedirs(OUT, exist_ok=True)
kc.SRC[:] = SRC
U = kc.load_all()

# ---------- панель по регионам ----------
V = U[~U.region_h.str.contains(DROP)]
R = V.groupby(["year", "type", "region_h"])[["reg", "valid", "invalid", "power", "ldpr", "kprf"]].sum(min_count=1).reset_index()
R["cast"] = R.valid + R.invalid
R["turnout"] = 100 * R.cast / R.reg
for k in ["power", "ldpr", "kprf"]:
    R[k + "_sh"] = 100 * R[k] / R.cast
R.to_csv(os.path.join(OUT, "region_panel_2003_2026.csv"), index=False)
W = kc.W
W.update({v: R.pivot(index="region_h", columns="year", values=v) for v in ["turnout", "power_sh", "ldpr_sh", "kprf_sh"]})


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
