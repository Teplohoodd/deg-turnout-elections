"""Рисунок 3: число ударов по району и изменение явки, 78 приграничных районов.
Запуск: python fig_3_border.py <border_areas.csv> <fig_3_border.png>"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1])
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
ACC = "#b5532a"
x = d.log26
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
labs = ["Изменение явки с 2016 по 2021 год,\nдо начала ударов (плацебо), п.п.",
        "Изменение явки с 2021 по 2026 год,\nпосле начала ударов, п.п."]
for ax, y, c, lab in zip(axs, [d.d21_turnout, d.d26_turnout], ["#6B6B6B", ACC], labs):
    ax.scatter(x, y, s=12, facecolors="none", edgecolors=c, lw=0.9)
    b = np.polyfit(x, y, 1); xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, np.polyval(b, xx), color="black", lw=1.6)
    ax.axhline(0, color="#6B6B6B", lw=0.6, ls=":")
    t = [0, 10, 100, 1000]; ax.set_xticks(np.log1p(t)); ax.set_xticklabels([str(v) for v in t])
    ax.set_xlabel("Число ударов по району с 24.02.2022\nдо 18.09.2026 (логарифмическая шкала)")
    ax.set_ylabel(lab); ax.yaxis.set_tick_params(labelleft=True)
fig.tight_layout(); fig.subplots_adjust(wspace=0.38)
fig.savefig(sys.argv[2])
