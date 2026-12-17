import pandas as pd,numpy as np
from pathlib import Path
r=pd.concat([pd.read_csv(p) for p in sorted(Path('outputs/schedule').glob('*.csv.gz'))]);assert r.fold.nunique()==12
keys=['protocol','tariff','capacity','policy','method'];metrics=['feasible','baseline_cost','saving','baseline_peak','peak_reduction','baseline_violation','violation','baseline_interval_violation','interval_violation','slack'];a=[]
for s,d in [('all',r),('yes',r[r.school_day=='yes']),('no',r[r.school_day=='no'])]:
 g=d.groupby(keys);z=g[metrics].mean();z['n']=g.size();z['stratum']=s;a.append(z.reset_index())
pd.concat(a).to_csv('outputs/schedule_summary.csv',index=False)
f=pd.concat([pd.read_csv(f'outputs/forecast_{p}_sums.csv') for p in ['P1','P2']]);keys=['protocol','model','population','stratum'];cols=['mae','pinball','cov50','cov80','cov90','width50','width80','width90'];g=f.groupby(keys)[['n']+cols].sum();g[cols]=g[cols].div(g.n,axis=0);g.to_csv('outputs/forecast_summary.csv')
# paired crossed school/fold bootstrap, family of selected models vs persistence, all and school-day strata, both protocols and metrics
rng=np.random.default_rng(2027);rows=[];schools=sorted(f.school_id.unique());folds=sorted(f.fold.unique());W=rng.multinomial(len(schools),np.ones(len(schools))/len(schools),size=20000);V=rng.multinomial(len(folds),np.ones(len(folds))/len(folds),size=20000);idx=pd.MultiIndex.from_product([schools,folds]);family=24
for p in ['P1','P2']:
 for stratum in ['all','yes']:
  d=f[(f.protocol==p)&(f.stratum==stratum)&(f.population=='all')];ref=d[d.model=='lag1_residual'].set_index(['school_id','fold']).reindex(idx).fillna(0)
  for model in ['local_selected','pooled_selected','partial_pool_selected']:
   a=d[d.model==model].set_index(['school_id','fold']).reindex(idx).fillna(0);assert np.array_equal(a.n,ref.n);n=a.n.to_numpy().reshape(len(schools),len(folds));den=np.einsum('bi,ij,bj->b',W,n,V)
   for m in ['mae','pinball']:
    x=(a[m]-ref[m]).to_numpy().reshape(n.shape);draw=np.einsum('bi,ij,bj->b',W,x,V)/den;lo,hi=np.quantile(draw,[.025/family,1-.025/family]);rows.append([p,stratum,model,m,x.sum()/n.sum(),lo,hi,family])
pd.DataFrame(rows,columns=['protocol','stratum','model','metric','difference','adjusted_low','adjusted_high','family']).to_csv('outputs/forecast_paired.csv',index=False)
