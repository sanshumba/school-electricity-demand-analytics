import argparse, os, pathlib, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import forecast_base as f
from sklearn.ensemble import GradientBoostingRegressor
A=argparse.ArgumentParser(); A.add_argument('--workers',type=int,default=3); A.add_argument('--folds',type=int,default=12); A.add_argument('--protocol',default='P1',choices=['P1','P2']); args=None
O=pathlib.Path('reviewer_results'); Q=f.Q

def job(task):
 p,k,s,depth=task; path=O/'raw_grid'/p/f'{k:02}'/f'{s}_{depth}.npz';path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists(): return str(path)
 d=f.D if s=='all' else f.D[f.D.school_id==s];o=f.D.timestamp.min()+pd.Timedelta(days=180+14*(k-1));v=o-pd.Timedelta(days=14);e=o+pd.Timedelta(days=14);cols=f.F+(['school_id'] if s=='all' else [])
 def fit(cut,b):
  a=d[(d.timestamp<cut)&d.target.notna()];x=pd.get_dummies(a[cols],dtype=float);z=pd.get_dummies(b[cols],dtype=float).reindex(columns=x.columns,fill_value=0);ok=x.notna().all(axis=1);assert z.notna().all().all();pred=np.empty((2,len(b),7))
  for j,q in enumerate(Q):
   m=GradientBoostingRegressor(loss='quantile',alpha=q,max_depth=depth,n_estimators=200,random_state=42).fit(x.loc[ok],a.loc[ok,'target'])
   for i,t in enumerate(m.staged_predict(z),1):
    if i in (100,200):pred[i//100-1,:,j]=t
  return pred
 a=fit(v,d[d.timestamp.between(v,o,inclusive='left')]);b=fit(o,d[d.timestamp.between(o,e,inclusive='left')]);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,val=a,test=b);tmp.replace(path);return str(path)

def process(a,method):
 if 'sort' in method:a=np.sort(a,axis=-1)
 if 'clip' in method:a=np.maximum(0,a)
 return a

def main():
 global args
 args=A.parse_args();p=args.protocol;f.init(p);D=f.D;schools=sorted(D.school_id.unique());tasks=[(p,k,s,d) for k in range(1,args.folds+1) for s in ['all']+schools for d in [3,5,7]]
 with ProcessPoolExecutor(max_workers=args.workers,initializer=f.init,initargs=(p,)) as pool:
  for i,r in enumerate(pool.map(job,tasks),1):print(p,i,len(tasks),r,flush=True)
 rows=[];choices=[];offsets=[];checks=[]
 for k in range(1,args.folds+1):
  o=D.timestamp.min()+pd.Timedelta(days=180+14*(k-1));v=o-pd.Timedelta(days=14);e=o+pd.Timedelta(days=14);va=D[D.timestamp.between(v,o,inclusive='left')];te=D[D.timestamp.between(o,e,inclusive='left')];y=va.raw_kwh.to_numpy();ok=np.isfinite(y)&(y>=0);raw={}
  for mode in ['local','pooled']:
   for depth in [3,5,7]:
    a=np.empty((2,len(va),7));b=np.empty((2,len(te),7))
    for s in (['all'] if mode=='pooled' else schools):
     z=np.load(O/'raw_grid'/p/f'{k:02}'/f'{s}_{depth}.npz');av=s=='all' or va.school_id.to_numpy()==s;bt=s=='all' or te.school_id.to_numpy()==s
     if s=='all':a[:]=z['val'];b[:]=z['test']
     else:a[:,av,:]=z['val'];b[:,bt,:]=z['test']
     old=pathlib.Path(f'outputs/grid/{p}/{k:02}/{s}_{depth}.npz')
     if old.exists():
      with np.load(old) as zz:checks.append([k,s,depth,float(np.max(abs(process(z['val'],'sort_clip')-zz['val']))),float(np.max(abs(process(z['test'],'sort_clip')-zz['test'])))])
    for i,t in enumerate([100,200]):raw[f'{mode}_d{depth}_t{t}']=(a[i],b[i])
  for method in ['raw','clip','sort','sort_clip']:
   fixed={n:(process(a,method),process(b,method)) for n,(a,b) in raw.items()};sel={}
   for n,(a,b) in fixed.items():rows.append(f.score(te,b,p,k,method+'__'+n))
   for mode in ['local','pooled']:
    loss,n=min((f.loss(y[ok],a[ok]).mean(),n) for n,(a,b) in fixed.items() if n.startswith(mode+'_'));sel[mode]=fixed[n];choices.append([p,k,method,mode,n,loss])
   loss,w=min((f.loss(y[ok],(w*sel['local'][0]+(1-w)*sel['pooled'][0])[ok]).mean(),w) for w in [0,.25,.5,.75,1]);choices.append([p,k,method,'blend',w,loss]);sel['blend']=tuple(w*a+(1-w)*b for a,b in zip(sel['local'],sel['pooled']))
   for n,(a,b) in sel.items():
    rows.append(f.score(te,b,p,k,method+'__'+n+'_selected'))
    if method=='sort_clip':
     delta=np.array([np.quantile(y[ok]-a[ok,j],q) for j,q in enumerate(Q)]);cal=process(b+delta,'sort_clip');rows.append(f.score(te,cal,p,k,'calibrated__'+n));offsets.append([p,k,n,*delta])
  print('scored',p,k,flush=True)
 d=pd.concat(rows);d.to_csv(O/f'{p}_review_sums.csv',index=False);g=d.groupby(['model','population','stratum']).sum(numeric_only=True);metrics=['mae','pinball','cov50','cov80','cov90','width50','width80','width90'];g[metrics]=g[metrics].div(g.n,axis=0);g[['n']+metrics].to_csv(O/f'{p}_review_summary.csv');pd.DataFrame(choices,columns=['protocol','fold','processing','mode','choice','validation_pinball']).to_csv(O/f'{p}_choices.csv',index=False);pd.DataFrame(offsets,columns=['protocol','fold','model',*f.QC]).to_csv(O/f'{p}_calibration_offsets.csv',index=False);pd.DataFrame(checks,columns=['fold','school','depth','max_val_difference','max_test_difference']).to_csv(O/f'{p}_checkpoint_comparison.csv',index=False)
if __name__=='__main__':main()
