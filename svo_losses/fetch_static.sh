#!/bin/sh
# Статичные файлы карты Медиазоны (200.zona.media) и справочник населённых пунктов ИНИД (зеркало NickyX3/russia_settlements)
set -e
mkdir -p /tmp/zona /tmp/ext
for f in urls.json.br distributed_markers.csv.br death_markers.csv.br location_names.csv.br death_location_names.csv.br; do
  curl -sS -o /tmp/zona/$f https://s3.zona.media/infographics/g200w/$f   # сервер отдаёт уже распакованный текст
done
git clone -q --depth 1 https://github.com/NickyX3/russia_settlements.git /tmp/ext/russia_settlements
# Списки по региону и типу: python3 fetch_lists.py /tmp/zona_api/lists  (121 запрос к 200.zona.media/api/case?region=…|type=…)
