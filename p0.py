"""Retrospective enhanced-data baseline; independent from prospective fits."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from sklearn.ensemble import GradientBoostingRegressor,HistGradientBoostingRegressor
from forecast import Q,F,score

def init():
 global D
 D=pd.read_csv('data/P1.csv.gz',parse_dates=['timestamp']);t=D.timestamp.dt;D['half_hour']=t.hour*2+t.minute//30;D['day_of_week']=t.dayofweek;D['weekend']=t.dayofweek>=5
 g=D.groupby('school_id').enhanced_kwh
 for k in [1,2,48,336]:D[f'lag{k}']=g.shift(k)
 for k in [48,336]:D[f'roll{k}']=g.transform(lambda x:x.shift().rolling(k).mean())
def job(task):
 k,s,kind,matched=task;path=Path(f'outputs/p0/{k:02}/{s}_{kind}_{matched}.csv.gz');path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():return str(path)
 d=D if s=='all' else D[D.school_id==s];o=D.timestamp.min()+pd.Timedelta(days=180+14*(k-1));tr=d[d.timestamp<o-pd.Timedelta(days=28 if matched else 0)];te=d[d.timestamp.between(o,o+pd.Timedelta(days=14),inclusive='left')];cols=F+(['school_id'] if s=='all' else []);x=pd.get_dummies(tr[cols],dtype=float);z=pd.get_dummies(te[cols],dtype=float).reindex(columns=x.columns,fill_value=0);ok=x.notna().all(axis=1);assert z.notna().all().all();pred=[]
 for q in Q:
  m=GradientBoostingRegressor(loss='quantile',alpha=q,random_state=42) if kind=='gbt' else HistGradientBoostingRegressor(loss='quantile',quantile=q,random_state=42,max_iter=100)
  m.fit(x.loc[ok],tr.loc[ok,'enhanced_kwh']);pred.append(m.predict(z))
 a=np.sort(np.column_stack(pred),axis=1);name=('pooled' if s=='all' else 'local')+'_'+kind+('_matched' if matched else '');r=score(te,a,'P0_raw',k,name);r=pd.concat([r,score(te.assign(raw_kwh=te.enhanced_kwh),a,'P0_enhanced',k,name)]);tmp=path.with_name(path.name+'.tmp');r.to_csv(tmp,index=False,compression='gzip');tmp.replace(path);return str(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);a=p.parse_args();init();tasks=[(k,s,kind,matched) for k in range(1,13) for kind in ['gbt','hist'] for s,matched in [(s,False) for s in sorted(D.school_id.unique())]+[('all',False),('all',True)]]
 with ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
  for x in pool.map(job,tasks):print(x,flush=True)
 r=pd.concat([pd.read_csv(x) for x in Path('outputs/p0').glob('*/*.csv.gz')]);r.to_csv('outputs/p0_sums.csv',index=False)
