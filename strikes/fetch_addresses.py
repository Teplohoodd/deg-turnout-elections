"""Точность привязки событий карты «Новой газеты Европа»: поле google_address (адрес, который вернул геокодер).
Координаты у событий с одним адресом совпадают, поэтому запрашиваю по одному событию на каждую уникальную точку.
Запуск: python fetch_addresses.py <raw>   -> raw/ng_point_addresses.csv"""
import sys, json, time, subprocess, os
import pandas as pd
RAW = sys.argv[1]
g = pd.read_json(f'{RAW}/ng_full_data.json')
pts = g.sort_values('event_id').groupby(['latitude', 'longitude']).event_id.first().reset_index()
out = f'{RAW}/ng_point_addresses.csv'
done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=['event_id', 'google_address', 'description'])
todo = [int(i) for i in pts.event_id if i not in set(done.event_id)]
print('points', len(pts), 'todo', len(todo))
rows = []
for k in range(0, len(todo), 200):
    r = subprocess.run(['curl', '-s', '-m', '120', '--compressed', '-A', 'Mozilla/5.0 (X11; Linux x86_64) Chrome/126', '-H', 'Content-Type: application/json',
                        '-X', 'POST', 'https://militarymap.novayagazeta.eu/get_events_info', '-d', json.dumps({'event_ids': todo[k:k + 200]})],
                       capture_output=True, text=True)
    try: d = json.loads(r.stdout)
    except Exception: print('fail at', k, r.stdout[:200]); break
    rows += [(e['event_id'], e.get('google_address'), (e.get('description') or '')[:300]) for e in d]
    time.sleep(1.5)
done = pd.concat([done, pd.DataFrame(rows, columns=done.columns)]).drop_duplicates('event_id')
pts.merge(done, on='event_id', how='left').to_csv(out, index=False)
print('saved', len(done))
