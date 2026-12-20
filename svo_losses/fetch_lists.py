import json,urllib.parse,urllib.request,os,sys,time
from concurrent.futures import ThreadPoolExecutor
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
types=['нацгвардия','мотострелковые войска','ВДВ','военные пилоты','моряки','морпехи','танковые войска','артиллерия','инженерные войска','другие войска','нет данных','спецназ','добровольцы','мобилизованные','войска связи','войсковая ПВО','военная полиция','МВД','автомобильные','РХБЗ','ЧВК','ФСБ','наземные авиаслужбы','заключенные','СК','военмед','ФСО','ЖД','срочники']
regions=json.load(open('regions.json'))
jobs=[('type',t) for t in types]+[('region',r) for r in regions]
def get(j):
    k,v=j; fn=f'{out}/{k}__{v.replace("/","_")}.json'
    if os.path.exists(fn): return j,'cached'
    url='https://200.zona.media/api/case?'+urllib.parse.urlencode({k:v})
    for a in range(4):
        try:
            d=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'curl/8.5.0'}),timeout=120).read(); json.loads(d); open(fn,'wb').write(d); return j,len(d)
        except Exception as e: time.sleep(3*(a+1)); err=e
    return j,'ERR '+str(err)
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(get,jobs): print(r,flush=True)
