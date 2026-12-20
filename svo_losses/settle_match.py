import pandas as pd,numpy as np
from scipy.spatial import cKDTree
from proj import to_latlon
ln=pd.read_csv('/tmp/zona/location_names.csv.br')
ln['lat'],ln['lon']=to_latlon(ln.center_x/100,ln.center_y/100)
s=pd.concat([pd.read_csv(f'/tmp/ext/russia_settlements/{f}',sep=';',dtype={'oktmo':str}) for f in ['settlements.csv','new-settlements.csv']],ignore_index=True).drop_duplicates('id')
s=s.dropna(subset=['latitude_dd','longitude_dd'])
def xyz(lat,lon):
    la,lo=np.radians(lat),np.radians(lon); return np.c_[np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)]
t=cKDTree(xyz(s.latitude_dd.values,s.longitude_dd.values))
d,j=t.query(xyz(ln.lat.values,ln.lon.values),k=5)
d=d*6371
# prefer same-name among 5 nearest within 10 km, else nearest
names=s.settlement.str.lower().str.replace('ё','е').values
key=ln.location_key.str.lower().str.replace('ё','е').str.replace(r'^(село|деревня|поселок|посёлок|станица|хутор|аул|пгт|рабочий поселок|город|слобода|поселок городского типа|кишлак|местечко)\s+','',regex=True).str.split(',').str[0].str.strip().values
pick=j[:,0].copy(); pd_=d[:,0].copy(); same=np.zeros(len(ln),bool)
for r in range(len(ln)):
    for k in range(5):
        if names[j[r,k]]==key[r] and d[r,k]<10: pick[r]=j[r,k]; pd_[r]=d[r,k]; same[r]=True; break
m=s.iloc[pick].reset_index(drop=True)
out=pd.DataFrame({'place_idx':ln.index,'zona_name':ln.location_key,'zona_count':ln['count'],'lat':ln.lat,'lon':ln.lon,
  'inid_id':m.id,'inid_name':m.settlement,'inid_type':m.type,'region_inid':m.region,'municipality':m.municipality,'oktmo':m.oktmo,'oktmo5':m.oktmo.str[:5],'dist_km':pd_,'name_match':same})
out.to_csv('/tmp/zona_settlement_match.csv',index=False)
print(out.dist_km.describe()); print('name match',same.mean(), 'weighted',(out.zona_count*same).sum()/out.zona_count.sum())
print('dist>5km share weighted', (out.zona_count*(out.dist_km>5)).sum()/out.zona_count.sum())
print(out[~out.name_match].sort_values('zona_count',ascending=False).head(25).to_string())
