# Погода в день голосования и явка

Итоговая записка: [REPORT.md](REPORT.md), там же описаны все таблицы и файлы.

Входные данные для сборки панелей: `data/` (архив выборов по УИК, в том числе `data/raw/2018.csv.zip`) и сшивка районов
`analysis_svo/v2/` (лежит в ветке `claude/project-thread-mbua0v`, папка `svo_losses/v2/`). Погода ERA5 скачивается
из открытого бакета Google ARCO-ERA5 кодом в `weather_turnout_v0.py` и `fe_comparison_6elections.py`.
