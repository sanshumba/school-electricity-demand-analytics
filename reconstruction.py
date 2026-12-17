import pandas as pd,numpy as np
from scipy.stats import norm
D=pd.read_csv('data/P1.csv.gz',parse_dates=['timestamp']);D['date']=D.timestamp.dt.normalize();raw=D.raw_kwh;enh=D.enhanced_kwh;present=D.raw_present.astype(bool) & raw.notna();zero=present & raw.eq(0);other=present & ~zero & ~np.isclose(raw,enh,atol=1e-9,rtol=0);insert=~D.raw_present.astype(bool);missing=D.raw_present.astype(bool)&raw.isna();D['missing_change']=np.where(missing,enh,0);D['missing_count']=missing
D['zero_change']=np.where(zero,enh-raw,0);D['other_change']=np.where(other,enh-raw,0);D['insert_change']=np.where(insert,enh,0);D['zero_count']=zero;D['other_count']=other;D['insert_count']=insert;cols=['zero_change','other_change','insert_change','zero_count','other_count','insert_count','missing_change','missing_count'];print(D[cols].sum());D[cols].sum().to_csv('outputs/reconstruction_totals.csv');daily=D.groupby(['school_id','date'])[cols].sum().reset_index();A=pd.read_csv('outputs/wp3_daily_audit.csv.gz',parse_dates=['date']).merge(daily,on=['school_id','date'],validate='one_to_one');A.groupby('max_loadshedding_stage')[cols].agg(['sum','mean']).to_csv('outputs/reconstruction_stage.csv');rows=[]
for pop,d in [('all',A),('matched',A[A.n==48])]:
 d=d.copy();d['difference']=d.zero_change+d.other_change+d.insert_change+d.missing_change
 if pop=='matched':assert np.allclose(d.difference,d.daily_kwh-d.raw_sum,atol=1e-6)
 for spec in ['season','month','continuous']:
  c=['max_loadshedding_stage','is_school_day'] if spec=='continuous' else ['high_loadshedding','severe_loadshedding','is_school_day'];cats=['school_id','season' if spec=='season' else 'month']+(['weekday'] if spec!='season' else []);X=np.column_stack([np.ones(len(d)),d[c].to_numpy(float),pd.get_dummies(d[cats].astype(str),drop_first=True,dtype=float)]);bread=np.linalg.pinv(X.T@X);dates=pd.date_range(A.date.min(),A.date.max());idx=dates.get_indexer(d.date)
  for outcome in ['difference','zero_change','other_change','insert_change']:
   y=d[outcome].to_numpy();beta=np.linalg.lstsq(X,y,rcond=None)[0];s=np.zeros((len(dates),X.shape[1]));np.add.at(s,idx,X*(y-X@beta)[:,None]);
   for bw in [7,14,28]:
    meat=s.T@s
    for lag in range(1,bw+1):
     g=s[lag:].T@s[:-lag];meat+=(1-lag/(bw+1))*(g+g.T)
    se=np.sqrt(max(0,(bread@meat@bread)[1,1]));rows.append([pop,spec,outcome,bw,beta[1],se,beta[1]-1.96*se,beta[1]+1.96*se,len(d)])
pd.DataFrame(rows,columns=['population','spec','outcome','bandwidth','estimate','se','low','high','n']).to_csv('outputs/reconstruction_dk.csv',index=False)
