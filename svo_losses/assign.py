import pandas as pd,numpy as np,json
from scipy.spatial import cKDTree
m=pd.read_csv('/tmp/zona/distributed_markers.csv.br',header=None,skiprows=1,names=['x','y','a','b'])
ln=pd.read_csv('/tmp/zona/location_names.csv.br')
has=(m.x!=0)|(m.y!=0); idx=np.where(has)[0]
pts=np.c_[m.x[idx],m.y[idx]]/100.
tree=cKDTree(pts); free=np.ones(len(idx),bool); place=np.full(len(m),-1)
order=ln.sort_values('count').index
for i in order:
    r=ln.loc[i]; k=int(r['count']); c=(r.center_x/100,r.center_y/100); kk=k
    while True:
        kq=min(len(idx),kk*3+20); d,j=tree.query(c,k=kq); j=np.atleast_1d(j); j=j[free[j]]
        if len(j)>=k or kq==len(idx): break
        kk*=4
    j=j[:k]; free[j]=False; place[idx[j]]=i
np.save('/tmp/place.npy',place)
ids=[x['id'] for x in json.load(open('/tmp/ruz.json'))]
ri=ln.index[ln.location_key=='Рузаевка'][0]
print('ruz correct',(place[ids]==ri).mean(), 'unassigned',(place[idx]<0).sum())
