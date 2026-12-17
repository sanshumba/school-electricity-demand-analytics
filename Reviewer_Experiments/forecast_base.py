import argparse, numpy as np,pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import GradientBoostingRegressor
Q=np.array([.05,.1,.25,.5,.75,.9,.95]); QC=['q05','q10','q25','q50','q75','q90','q95']; F='lag1 lag2 lag48 lag336 roll48 roll336 half_hour day_of_week month weekend holidayType season term dayType schoolDay'.split()
def init(p):
 global D
 D=pd.read_csv(f'data/{p}.csv.gz',parse_dates=['timestamp']); t=D.timestamp.dt; D['half_hour']=t.hour*2+t.minute//30;D['day_of_week']=t.dayofweek;D['weekend']=t.dayofweek>=5

def job(task):
 p,k,s,depth=task; path=Path(f'outputs/grid/{p}/{k:02}/{s}_{depth}.npz');path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():return str(path)
 d=D if s=='all' else D[D.school_id==s]; o=D.timestamp.min()+pd.Timedelta(days=180+14*(k-1));v=o-pd.Timedelta(days=14); e=o+pd.Timedelta(days=14); cols=F+(['school_id'] if s=='all' else [])
 tr=d[(d.timestamp<v)&d.target.notna()]; va=d[d.timestamp.between(v,o,inclusive='left')]; te=d[d.timestamp.between(o,e,inclusive='left')]; full=d[(d.timestamp<o)&d.target.notna()]
 def fit(a,b):
  x=pd.get_dummies(a[cols],dtype=float); z=pd.get_dummies(b[cols],dtype=float).reindex(columns=x.columns,fill_value=0);ok=x.notna().all(axis=1); assert z.notna().all().all(); pred=np.empty((2,len(b),7))
  for j,q in enumerate(Q):
   m=GradientBoostingRegressor(loss='quantile',alpha=q,max_depth=depth,n_estimators=200,random_state=42).fit(x.loc[ok],a.loc[ok,'target'])
   for i,t in enumerate(m.staged_predict(z),1):
    if i in (100,200):pred[i//100-1,:,j]=t
  return np.maximum(0,np.sort(pred,axis=2))
 a=fit(tr,va); b=fit(full,te); assert np.isfinite(a).all() and np.isfinite(b).all(); tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,val=a,test=b);tmp.replace(path);return str(path)
def loss(y,a):
 e=y[:,None]-a;return np.maximum(Q*e,(Q-1)*e).mean(1)
def score(frame,a,p,k,model):
 y=frame.raw_kwh.to_numpy();r=frame[['school_id','schoolDay']].copy();r['mae']=abs(y-a[:,3]);r['pinball']=loss(y,a)
 for n,l,h in [(50,2,4),(80,1,5),(90,0,6)]:r[f'cov{n}']=(y>=a[:,l])&(y<=a[:,h]);r[f'width{n}']=a[:,h]-a[:,l]
 out=[]
 for pop,mask in [('all',np.isfinite(y)&(y>=0)),('positive',np.isfinite(y)&(y>0)),('zero',y==0)]:
  for stratum in ['all','yes','no']:
   g=r[mask & ((r.schoolDay==stratum) if stratum!='all' else True)].drop(columns='schoolDay').groupby('school_id');z=g.sum();z['n']=g.size();z=z.reset_index();z['protocol']=p;z['fold']=k;z['model']=model;z['population']=pop;z['stratum']=stratum;out.append(z)
 return pd.concat(out)
def summarise(p,folds):
 rows=[];choices=[]
 for k in range(1,folds+1):
  o=D.timestamp.min()+pd.Timedelta(days=180+14*(k-1));v=o-pd.Timedelta(days=14);e=o+pd.Timedelta(days=14);va=D[D.timestamp.between(v,o,inclusive='left')];te=D[D.timestamp.between(o,e,inclusive='left')];tr=D[D.timestamp<o];yv=va.raw_kwh.to_numpy();valid=np.isfinite(yv)&(yv>=0); selected={}; fixed={}
  for mode in ['local','pooled']:
   for depth in [3,5,7]:
    if mode=='pooled': z=np.load(f'outputs/grid/{p}/{k:02}/all_{depth}.npz');a,b=z['val'],z['test']
    else:
     a=np.empty((2,len(va),7));b=np.empty((2,len(te),7))
     for s in sorted(D.school_id.unique()):
      z=np.load(f'outputs/grid/{p}/{k:02}/{s}_{depth}.npz');a[:,va.school_id.to_numpy()==s,:]=z['val'];b[:,te.school_id.to_numpy()==s,:]=z['test']
    for i,trees in enumerate([100,200]):
     name=f'{mode}_d{depth}_t{trees}';fixed[name]=(a[i],b[i]);rows.append(score(te,b[i],p,k,name))
   candidates=[(np.mean(loss(yv[valid],a[valid])),n) for n,(a,b) in fixed.items() if n.startswith(mode+'_')];best=min(candidates)[1];selected[mode]=fixed[best];choices.append([p,k,mode,best,min(candidates)[0]]);rows.append(score(te,selected[mode][1],p,k,mode+'_selected'))
  candidates=[]
  for w in [0,.25,.5,.75,1]:
   a=w*selected['local'][0]+(1-w)*selected['pooled'][0];candidates.append((loss(yv[valid],a[valid]).mean(),w))
  _,w=min(candidates);choices.append([p,k,'partial_pool',w,min(candidates)[0]]);rows.append(score(te,w*selected['local'][1]+(1-w)*selected['pooled'][1],p,k,'partial_pool_selected'))
  for lag in ['lag1','lag48','lag336']:
   res=tr.target-tr[lag]; offsets=res.groupby(tr.school_id).quantile(Q).unstack().reindex(index=te.school_id,columns=Q).to_numpy();offsets=np.where(np.isfinite(offsets),offsets,res.quantile(Q).to_numpy());rows.append(score(te,np.maximum(0,te[lag].to_numpy()[:,None]+offsets),p,k,lag+'_residual'))
  lookup=tr.groupby(['school_id','day_of_week','half_hour']).target.quantile(Q).unstack().reindex(columns=Q);a=lookup.reindex(pd.MultiIndex.from_frame(te[['school_id','day_of_week','half_hour']])).to_numpy();fallback=tr.groupby('school_id').target.quantile(Q).unstack().reindex(index=te.school_id,columns=Q).to_numpy();a=np.where(np.isfinite(a),a,fallback);a=np.where(np.isfinite(a),a,tr.target.quantile(Q).to_numpy());rows.append(score(te,a,p,k,'historical_quantiles'))
 pd.concat(rows).to_csv(f'outputs/forecast_{p}_sums.csv',index=False);pd.DataFrame(choices,columns=['protocol','fold','mode','choice','validation_pinball']).to_csv(f'outputs/choices_{p}.csv',index=False)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=2);a.add_argument('--folds',type=int,default=12);args=a.parse_args()
 for p in ['P1','P2']:
  init(p);tasks=[(p,k,s,d) for k in range(1,args.folds+1) for s in ['all']+sorted(D.school_id.unique()) for d in [3,5,7]]
  with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,)) as pool:
   for i,r in enumerate(pool.map(job,tasks),1):print(p,i,len(tasks),r,flush=True)
  summarise(p,args.folds)
