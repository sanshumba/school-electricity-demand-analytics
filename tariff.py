import numpy as np

def prices(date, rates="import", bands="municipal"):
    winter=date.month in (6,7,8)
    off,std,peak=(1.4664,2.698,8.9084) if winter else (1.42,2.0001,2.9049)
    if rates == "export": off,std,peak=(1.0138,1.8669,6.1620) if winter else (.8775,1.3831,2.0100)
    p=np.full(48,off)
    if bands == "simplified":
        if date.weekday()<5: p[16:30]=std; p[16:18]=peak
        return p
    def band(a,b,r): p[2*a:2*b]=r
    if date.weekday()<5:
        band(6,22,std)
        band(6 if winter else 7,8 if winter else 9,peak)
        band(17 if winter else 18,20 if winter else 21,peak)
    elif date.weekday()==5:
        band(7,12,std);band(17 if winter else 18,19 if winter else 20,std)
    else: band(17,19,std)
    return p
