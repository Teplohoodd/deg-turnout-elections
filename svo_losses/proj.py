import numpy as np
bR,xR,SR=7655.04,2215040,4570880
def to_latlon(xkm,ykm):
    n=xkm*1e3+xR; r=(bR-ykm)*1e3+SR
    lon=n/20037508.34*180
    lat=np.arctan(np.exp(r/20037508.34*np.pi))/np.pi*360-90
    return lat,lon
