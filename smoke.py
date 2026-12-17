import numpy as np, pandas as pd, forecast
from sklearn.ensemble import GradientBoostingRegressor
forecast.init('P1')
s=sorted(forecast.D.school_id.unique())[0]
d=forecast.D[forecast.D.school_id==s].dropna(subset=forecast.F+['target']).iloc[:800]
x=pd.get_dummies(d[forecast.F],dtype=float); a=[]
for q in forecast.Q:
 m=GradientBoostingRegressor(loss='quantile',alpha=q,max_depth=3,n_estimators=5,random_state=42).fit(x.iloc[:600],d.target.iloc[:600]);a.append(m.predict(x.iloc[600:]))
a=np.maximum(0,np.sort(np.array(a).T,axis=1));assert a.shape==(200,7) and np.isfinite(a).all();print('Reduced forecasting smoke test passed: 7 fits, 200 predictions each')
