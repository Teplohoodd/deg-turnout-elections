#!/bin/sh
# Сырые данные. Запуск: sh fetch.sh <raw> <ext>
UA='Mozilla/5.0 (X11; Linux x86_64) Chrome/126'
mkdir -p "$1" "$2"
curl -s --compressed -A "$UA" -o "$1/ng_full_data.json" https://militarymap.novayagazeta.eu/full_data      # карта «Новой газеты Европа», обновляется каждые 15 минут
curl -sL -o "$1/ged261-csv.zip" https://ucdp.uu.se/downloads/ged/ged261-csv.zip && unzip -o -q "$1/ged261-csv.zip" -d "$1"   # UCDP GED 26.1 (до конца 2025)
curl -sL -o "$1/GEDEvent_v26_01_26_09.csv" https://ucdp.uu.se/downloads/candidateged/GEDEvent_v26_01_26_09.csv              # UCDP Candidate, январь–сентябрь 2026
for f in settlements.csv new-settlements.csv; do curl -sL -o "$2/$f" https://raw.githubusercontent.com/NickyX3/russia_settlements/master/$f; done
