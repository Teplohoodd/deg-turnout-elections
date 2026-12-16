"""Сборка датасета выборов в Госдуму 2011/2016/2021 по УИК.

Вход: raw/{2011,2016,2021}.csv.zip из github.com/dkobak/elections (скрейп ЦИК, С. Шпилькин).
Выход: elections_uik_2011_2021.parquet/.csv.gz, elections_region_2011_2021.csv, deg_2021_by_region.csv.

Запуск: python build_dataset.py [папка_data]   (по умолчанию папка, где лежит скрипт)
Нужны pandas, numpy, pyarrow.
"""
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(OUT, "raw")
YEARS = [2011, 2016, 2021]
SOURCE = "dkobak/elections (scrape of vybory.izbirkom.ru by S. Shpilkin)"

REG_FIX = {
    "Город Москва": "город Москва",
    "Город Санкт-Петербург": "город Санкт-Петербург",
    "Кемеровская область": "Кемеровская область - Кузбасс",
}
DEG7 = ["город Москва", "Курская область", "Мурманская область", "Нижегородская область",
        "Ростовская область", "Ярославская область", "город Севастополь"]


def load(year):
    with zipfile.ZipFile(os.path.join(RAW, f"{year}.csv.zip")) as z:
        return pd.read_csv(z.open(z.namelist()[0]), low_memory=False)


def pick(cols, *pats, exclude=None):
    """Единственная колонка, в названии которой есть все шаблоны."""
    out = [c for c in cols if all(re.search(p, c, re.I) for p in pats)
           and not (exclude and re.search(exclude, c, re.I))]
    assert len(out) == 1, (pats, out)
    return out[0]


def harmonize(df, year):
    c = list(df.columns)
    B = "избирательных бюллетеней"
    o = pd.DataFrame({"year": year, "region_raw": df["region"],
                      "oik": df["oik"] if "oik" in df else pd.NA,
                      "tik": df["tik"], "uik": df["uik"].astype("string")})
    o["voters_registered"] = df[pick(c, "Число избирателей, вн")]
    o["ballots_received"] = df[pick(c, B, "полученных участковой")]
    o["ballots_early"] = df[pick(c, B, "досрочно")]
    o["ballots_in_station"] = df[pick(c, B, "выданных", "в помещении")]
    o["ballots_outside"] = df[pick(c, B, "выданных", "вне помещения")]
    o["ballots_cancelled"] = df[pick(c, "^Число погашенных избирательных")]
    o["ballots_portable_box"] = df[pick(c, "переносных ящиках")]
    o["ballots_stationary_box"] = df[pick(c, "стационарных ящиках")]
    o["invalid"] = df[pick(c, "недействительных")]
    o["valid"] = df[pick(c, "^Число действительных")]
    o["er_votes"] = df[pick(c, "ЕДИНАЯ РОССИЯ")]
    o["kprf_votes"] = df[pick(c, "Коммунистическая партия Российской Федерации", exclude="коммунисты")]
    o["ldpr_votes"] = df[pick(c, "ЛДПР|Либерально-демократическая")]
    o["sr_votes"] = df[pick(c, "СПРАВЕДЛИВАЯ РОССИЯ")]
    o["yabloko_votes"] = df[pick(c, "ЯБЛОКО")]
    o["nl_votes"] = df[pick(c, "НОВЫЕ ЛЮДИ")] if any("НОВЫЕ ЛЮДИ" in x for x in c) else np.nan
    o["url"] = df["url"]
    return o


def build():
    H = pd.concat([harmonize(load(y), y) for y in YEARS], ignore_index=True)
    H["region"] = H.region_raw.replace(REG_FIX)
    assert set(DEG7) <= set(H.region)
    H["deg_region_2021"] = H.region.isin(DEG7)
    H["uik_num"] = H.uik.str.extract(r"(\d+)")[0].astype(float)
    # ДЭГ 2021: псевдо-ТИК в 6 регионах; в Москве УИК №5001-5015 (допущение по номерам и размеру)
    H["is_deg"] = (H.year == 2021) & (
        (H.tik == "Дистанционное электронное голосование")
        | ((H.region == "город Москва") & H.uik_num.between(5001, 5015)))
    H["source"] = SOURCE
    H["ballots_issued"] = H[["ballots_early", "ballots_in_station", "ballots_outside"]].sum(axis=1)
    H["ballots_in_boxes"] = H.ballots_portable_box + H.ballots_stationary_box
    cast = H.valid + H.invalid
    H["turnout"] = np.where(H.voters_registered > 0, cast / H.voters_registered, np.nan)
    H["er_share"] = np.where(cast > 0, H.er_votes / cast, np.nan)
    H["chk_boxes_eq_valid_invalid"] = H.ballots_in_boxes == cast
    H["chk_issued_ge_boxes"] = H.ballots_issued >= H.ballots_in_boxes
    H["flag_high_turnout_er"] = (H.turnout > 0.8) & (H.er_share > 0.8)
    H["flag_empty"] = (H.voters_registered == 0) | (cast == 0)

    cols = ["year", "region", "region_raw", "oik", "tik", "uik", "uik_num", "is_deg", "deg_region_2021",
            "voters_registered", "ballots_received", "ballots_early", "ballots_in_station", "ballots_outside",
            "ballots_issued", "ballots_cancelled", "ballots_portable_box", "ballots_stationary_box",
            "ballots_in_boxes", "invalid", "valid", "turnout", "er_votes", "er_share", "kprf_votes",
            "ldpr_votes", "sr_votes", "yabloko_votes", "nl_votes", "chk_boxes_eq_valid_invalid",
            "chk_issued_ge_boxes", "flag_high_turnout_er", "flag_empty", "source", "url"]
    H = H[cols]
    for c in ["oik", "tik", "region", "region_raw"]:
        H[c] = H[c].astype("string")
    H.to_parquet(os.path.join(OUT, "elections_uik_2011_2021.parquet"), index=False)
    H.to_csv(os.path.join(OUT, "elections_uik_2011_2021.csv.gz"), index=False)

    S = ["voters_registered", "ballots_issued", "ballots_in_boxes", "valid", "invalid", "er_votes", "kprf_votes"]

    def agg(h, lab):
        g = h.groupby(["year", "region"])[S].sum().reset_index()
        g["part"] = lab
        return g

    R = pd.concat([agg(H, "all"), agg(H[~H.is_deg], "paper_only"), agg(H[H.is_deg], "deg_only")])
    R["turnout"] = (R.valid + R.invalid) / R.voters_registered
    R["er_share"] = R.er_votes / (R.valid + R.invalid)
    R["deg_region_2021"] = R.region.isin(DEG7)
    R.to_csv(os.path.join(OUT, "elections_region_2011_2021.csv"), index=False)

    d = R[(R.part == "deg_only") & (R.year == 2021)][["region", "voters_registered", "valid", "invalid", "er_votes"]].copy()
    tot = R[(R.part == "all") & (R.year == 2021)].set_index("region").voters_registered
    d["deg_share_of_registered"] = (d.voters_registered / d.region.map(tot)).round(4)
    d["deg_turnout"] = ((d.valid + d.invalid) / d.voters_registered).round(4)
    d["deg_er_pct"] = (d.er_votes / (d.valid + d.invalid)).round(4)
    d.to_csv(os.path.join(OUT, "deg_2021_by_region.csv"), index=False)

    nat = H.groupby("year")[["voters_registered", "ballots_issued", "valid", "invalid", "er_votes"]].sum()
    print("Явка (выдано/избиратели), %:", (100 * nat.ballots_issued / nat.voters_registered).round(2).to_dict())
    print("ЕР, % от бюллетеней в ящиках:", (100 * nat.er_votes / (nat.valid + nat.invalid)).round(2).to_dict())
    return H


if __name__ == "__main__":
    build()
