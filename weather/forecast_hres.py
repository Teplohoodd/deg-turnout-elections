"""Прогноз осадков на часы голосования, выпущенный накануне (ECMWF HRES, WeatherBench2, сетка 0,25°, 2016–2022).
Запуск прогноза: 12 UTC дня перед первым днём голосования. Окно 08–20 местного, границы округлены до 6 ч наружу.
Выход: forecast_hres.csv (year, sh, area_id, fc_rain мм/день). Запуск: python forecast_hres.py <cache> <areas_csv> <out_csv>"""
import sys, os, math, numpy as np, pandas as pd, requests, numcodecs
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from era5lib import ELECT, TZ

CACHE, AREAS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
B = 'https://storage.googleapis.com/weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr/'
meta = requests.get(B + '.zmetadata').json()['metadata']
def arr(name, key='0'):
    za = meta[name + '/.zarray']; raw = requests.get(f'{B}{name}/{key}').content
    return np.frombuffer(numcodecs.get_codec(za['compressor']).decode(raw), dtype=za['dtype'])
lat = arr('latitude'); lon = arr('longitude'); tim = arr('time'); lead = arr('prediction_timedelta')
lead_h = lead / 3.6e12 if lead.max() > 1e6 else lead  # на случай наносекунд
A = pd.read_csv(AREAS); A = A[A.in_all_years == True].copy()
A['utc'] = A.region.map(lambda r: next((k for k, v in TZ.items() if any(s in r for s in v)), 3))
A['gi'] = [int(np.argmin(abs(lat - x))) for x in A.lat]; A['gj'] = [int(np.argmin(abs(lon - (x % 360)))) for x in A.lon]
T16 = datetime(2016, 1, 1)
def field(ti, li):
    fn = f'{CACHE}/hres_tp_{ti}_{li}.npy'
    if os.path.exists(fn): return np.load(fn)
    a = arr('total_precipitation', f'{ti}.{li}.0.0').reshape(721, 1440); np.save(fn, a); return a
rows = []
for y in ['2016', '2018', '2021']:
    for sh in (0, -7, 7):
        days = [(datetime.fromisoformat(d) + timedelta(days=sh)) for d in ELECT[y]]
        init = days[0] - timedelta(hours=12)  # 12 UTC накануне
        ti = int(np.where(tim == int((init - T16).total_seconds() // 3600))[0][0])
        acc = {}
        for d in days:
            for off in sorted(A.utc.unique()):
                off = int(off)
                s = (d + timedelta(hours=8 - off) - init).total_seconds() / 3600; e = (d + timedelta(hours=20 - off) - init).total_seconds() / 3600
                s6, e6 = int(math.floor(s / 6) * 6), int(math.ceil(e / 6) * 6)
                F = field(ti, int(np.where(lead_h == e6)[0][0])) - field(ti, int(np.where(lead_h == s6)[0][0]))
                sub = A[A.utc == off]
                for aid, i, j in zip(sub.area_id, sub.gi, sub.gj):
                    acc.setdefault(aid, []).append(F[i, j] * 1000 * 12 / (e6 - s6))  # мм за 12 ч окна
        rows += [(int(y), sh, aid, float(np.mean(v))) for aid, v in acc.items()]
pd.DataFrame(rows, columns=['year', 'sh', 'area_id', 'fc_rain']).to_csv(OUT, index=False)
print(pd.DataFrame(rows, columns=['year', 'sh', 'area_id', 'fc_rain']).groupby(['year', 'sh']).fc_rain.describe().round(2))
