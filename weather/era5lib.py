"""Общие функции: загрузка часов ERA5 (Google ARCO-ERA5) по России, районы с часовыми поясами,
агрегирование по окну местного времени. Используется в extensions_v1.py."""
import os, numpy as np, pandas as pd, requests, numcodecs
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
T0 = datetime(1900, 1, 1)
ELECT = {'2011': ['2011-12-04'], '2016': ['2016-09-18'], '2018': ['2018-03-18'],
         '2021': ['2021-09-17', '2021-09-18', '2021-09-19'], '2024': ['2024-03-15', '2024-03-16', '2024-03-17'],
         '2026': ['2026-09-18', '2026-09-19', '2026-09-20']}
TZ = {2: ['Калининград'], 4: ['Самарск', 'Удмурт', 'Астрахан', 'Саратов', 'Ульянов'],
      5: ['Башкорт', 'Курган', 'Оренбург', 'Пермск', 'Свердлов', 'Тюменск', 'Челябин', 'Ханты', 'Ямало'], 6: ['Омская'],
      7: ['Алтайский', 'Республика Алтай', 'Кемеров', 'Новосибир', 'Томская', 'Красноярск', 'Тыва', 'Хакас'],
      8: ['Иркутск', 'Бурят'], 9: ['Забайкал', 'Амурская', 'Саха'], 10: ['Примор', 'Хабаров', 'Еврей'],
      11: ['Магадан', 'Сахалин'], 12: ['Камчат', 'Чукот']}


class ERA5:
    def __init__(self, cache, areas_csv):
        self.cache = cache; os.makedirs(cache, exist_ok=True)
        self.meta = requests.get(BASE + '.zmetadata').json()['metadata']
        lat, lon = self._coord('latitude'), self._coord('longitude')
        self.ilat = np.where((lat >= 41) & (lat <= 78))[0]; self.ilon = np.where((lon >= 19) & (lon <= 190))[0]
        glat, glon = lat[self.ilat], lon[self.ilon]
        A = pd.read_csv(areas_csv); A = A[A.in_all_years == True].copy()
        A['utc'] = A.region.map(lambda r: next((k for k, v in TZ.items() if any(s in r for s in v)), 3))
        A['gi'] = [int(np.argmin(abs(glat - x))) for x in A.lat]; A['gj'] = [int(np.argmin(abs(glon - (x % 360)))) for x in A.lon]
        self.A = A

    def _coord(self, name):
        za = self.meta[name + '/.zarray']; raw = requests.get(f'{BASE}{name}/0').content
        return np.frombuffer(numcodecs.get_codec(za['compressor']).decode(raw), dtype=za['dtype'])[:za['shape'][0]]

    def fetch(self, var, h):
        fn = f'{self.cache}/era5_{var}_{h}.npy'
        if os.path.exists(fn): return
        za = self.meta[var + '/.zarray']
        for _ in range(4):
            try:
                r = requests.get(f'{BASE}{var}/{h}.0.0', timeout=60); r.raise_for_status(); break
            except Exception as ex: err = ex
        else:
            print('fail', var, h, err); return
        a = np.frombuffer(numcodecs.get_codec(za['compressor']).decode(r.content), dtype='<f4').reshape(721, 1440)
        np.save(fn, a[np.ix_(self.ilat, self.ilon)])

    def fetch_many(self, var, hours):
        with ThreadPoolExecutor(16) as ex: list(ex.map(lambda h: self.fetch(var, h), sorted(set(hours))))

    def load(self, var, h): return np.load(f'{self.cache}/era5_{var}_{h}.npy')

    @staticmethod
    def hours(day, off, local_from, local_to):
        """Часы ERA5 (часы с 1900, UTC), отметки local_from..local_to включительно, местное время дня day."""
        d0 = datetime.fromisoformat(day)
        return [int((d0 + timedelta(hours=hh - off) - T0).total_seconds() // 3600) for hh in range(local_from, local_to + 1)]

    def window(self, days, var, local_from, local_to, how):
        """Среднее по дням: how='sum' (осадки, мм) или 'mean' (облачность, доля)."""
        rows = []
        for d in days:
            for off in sorted(self.A.utc.unique()):
                off = int(off); sub = self.A[self.A.utc == off]
                hs = self.hours(d, off, local_from, local_to)
                X = np.stack([self.load(var, h) for h in hs])
                F = X.sum(0) * 1000 if how == 'sum' else X.mean(0)
                rows += [(aid, F[i, j]) for aid, i, j in zip(sub.area_id, sub.gi, sub.gj)]
        return pd.DataFrame(rows, columns=['area_id', 'v']).groupby('area_id').v.mean()

    def all_hours(self, days, local_from, local_to):
        return [h for d in days for off in self.A.utc.unique() for h in self.hours(d, int(off), local_from, local_to)]
