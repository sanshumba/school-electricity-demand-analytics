import argparse, pathlib, zipfile, numpy as np, pandas as pd
from itertools import combinations
A=argparse.ArgumentParser(); A.add_argument('--root',default='.'); A.add_argument('--draws',type=int,default=20000); args=A.parse_args()
root=pathlib.Path(args.root).resolve(); O=root/'outputs'; T=root/'reviewer_results'; T.mkdir(exist_ok=True)
rng=np.random.default_rng(20261216)
def read(pattern):
 files=sorted(O.glob(pattern)); assert files,pattern
 return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
def compare(a,b,metric,conditional=False,forecast=False,family=1):
 keys=['school_id','fold' if forecast else 'date']
 a=a.set_index(keys); b=b.set_index(keys); assert a.index.is_unique and b.index.is_unique
 assert set(a.index)==set(b.index),'unpaired population'
 b=b.reindex(a.index)
 def parts(d):
  if forecast:return d[metric],d.n
  if conditional:return d[metric].where(d.complete,0),d.complete.astype(float)
  return d[metric].astype(float),pd.Series(1.,index=d.index)
 schools=sorted(a.index.get_level_values(0).unique())
 times=sorted(a.index.get_level_values(1).unique()) if forecast else pd.date_range(pd.to_datetime(a.index.get_level_values(1)).min(),pd.to_datetime(a.index.get_level_values(1)).max()).strftime('%Y-%m-%d').tolist()
 def mat(x):return x.unstack().reindex(index=schools,columns=times).fillna(0).to_numpy(float)
 x,n=map(mat,parts(a)); y,m=map(mat,parts(b)); ns,nt=x.shape
 assert n.sum()>0 and m.sum()>0
 out=[]
 for start in range(0,args.draws,200):
  k=min(200,args.draws-start); sw=rng.multinomial(ns,np.ones(ns)/ns,size=k)
  if forecast:tw=rng.multinomial(nt,np.ones(nt)/nt,size=k)
  else:
   starts=rng.integers(nt,size=(k,int(np.ceil(nt/14)))); ix=((starts[:,:,None]+np.arange(14))%nt).reshape(k,-1)[:,:nt]
   tw=np.array([np.bincount(i,minlength=nt) for i in ix])
  def total(v):return ((sw@v)*tw).sum(axis=1)
  with np.errstate(divide='ignore',invalid='ignore'):out.extend(total(x)/total(n)-total(y)/total(m))
 out=np.asarray(out); valid=out[np.isfinite(out)]; assert len(valid)>=.95*args.draws
 lo,hi=np.quantile(valid,[.025/family,1-.025/family])
 return [len(a),x.sum()/n.sum()-y.sum()/m.sum(),lo,hi,len(valid),family]
def save(rows,name,cols):
 pd.DataFrame(rows,columns=cols+['n','difference','low','high','valid_draws','family']).to_csv(T/name,index=False)
rows=[]
for protocol in ['P1','P2']:
 d=read(f'forecast_{protocol}_sums.csv')
 for stratum in ['all','yes','no']:
  g=d[(d.population=='all')&(d.stratum==stratum)]
  for a,b in [('pooled_selected','local_selected'),('partial_pool_selected','pooled_selected')]:
   for metric in ['mae','pinball']:
    rows.append([protocol,stratum,a,b,metric]+compare(g[g.model==a],g[g.model==b],metric,forecast=True,family=24))
save(rows,'direct_forecast.csv',['protocol','stratum','a','b','metric'])
print('Forecast contrasts complete',flush=True)
# load only selected schedule records, one fold at a time
parts=[]
for f in sorted(O.glob('schedule/*.csv.gz')):
 d=pd.read_csv(f);parts.append(d[(d.protocol=='P1')&(d.tariff=='import_municipal')&(d.capacity=='all95')&(d.policy=='neutral')&d.method.isin(['cost','lex','uniform'])])
d=pd.concat(parts);rows=[]
for stratum in ['all','yes','no']:
 g=d if stratum=='all' else d[d.school_day==stratum]
 for a,b in [('uniform','cost'),('lex','cost'),('uniform','lex')]:
  for metric in ['saving','peak_reduction']:
   rows.append([stratum,a,b,metric]+compare(g[g.method==a],g[g.method==b],metric,family=18))
save(rows,'tie_break.csv',['stratum','a','b','metric'])
print('Tie-breaking complete',flush=True)
def fixed(s):
 parts=[]
 for f in sorted(O.glob(f'recovery/{s}/recovery_*.csv.gz')):
  d=pd.read_csv(f);parts.append(d[(d.fold>=4)&(d.protocol=='P1')&(d.flexibility==.1)&(d.policy=='q50')&(d.end==48)&(d['mode']=='forecast_cap')])
 return pd.concat(parts)
scenarios=['export_simplified','import_simplified','export_municipal','import_municipal']; F={s:fixed(s) for s in scenarios}; rows=[]
for a,b in combinations(scenarios,2):
 for metric in ['saving','peak_reduction','complete']:
  rows.append([a,b,metric]+compare(F[a],F[b],metric,conditional=metric!='complete',family=18))
save(rows,'tariff_contrasts.csv',['a','b','metric'])
g=read('recovery/import_municipal/adaptive_choices.csv.gz');g=g[g.protocol=='P1']; f=F['import_municipal']; immediate=f.assign(complete=True,saving=0.,peak_reduction=0.,remaining=0.)
# reconstruct cost-aware choices using strictly prior folds
parts=[]
for path in sorted(O.glob('recovery/import_municipal/recovery_*.csv.gz')):
 d=pd.read_csv(path);parts.append(d[(d.protocol=='P1')&(d.end==48)&(d['mode']=='forecast_cap')])
r=pd.concat(parts);r['score']=r.saving.where(r.complete); choices=[]
for fold in range(4,13):
 h=r[r.fold<fold].groupby(['school_id','flexibility','policy']).agg(completion=('complete','mean'),score=('score','mean')).reset_index()
 for sid,day in r[r.fold==fold].groupby('school_id'):
  for threshold in [.9,.95,.98,1.]:
   c=h[(h.school_id==sid)&(h.completion>=threshold)&(h.score>1e-8)].sort_values(['score','flexibility','policy'],ascending=[False,True,True])
   v=day[(day.flexibility==c.iloc[0].flexibility)&(day.policy==c.iloc[0].policy)] if len(c) else day.drop_duplicates('date').assign(complete=True,saving=0.,peak_reduction=0.,remaining=0.,flexibility=0.,policy='fallback')
   choices.append(v.assign(threshold=threshold))
c=pd.concat(choices);c.to_csv(T/'cost_aware_choices.csv.gz',index=False)
for _,v in c.groupby('threshold'):
 assert v.sort_values(['school_id','date'])[['school_id','date','complete','saving','peak_reduction']].reset_index(drop=True).equals(c[c.threshold==.9].sort_values(['school_id','date'])[['school_id','date','complete','saving','peak_reduction']].reset_index(drop=True)), 'Cost-aware policies differ; do not collapse'
rows=[];summary=[]
for name,d in [('adaptive',g),('cost_aware',c)]:
 for threshold,v in d.groupby('threshold'):
  summary.append([name,threshold,len(v),v.complete.mean(),(v.policy=='fallback').mean(),v.loc[v.complete,'saving'].mean(),v.loc[v.complete,'peak_reduction'].mean(),v.remaining.mean()])
  if name=='cost_aware' and threshold!=.9:
   continue
  for base,b in [('fixed',f),('immediate',immediate)]:
   for metric in ['saving','peak_reduction','complete']:
    if metric=='complete' and v.complete.all() and b.complete.all(): continue
    rows.append([name,threshold,base,metric]+compare(v,b,metric,conditional=metric!='complete',family=25))
assert len(rows)==25, 'Adaptive family differs; inspect before reporting'
save(rows,'adaptive_contrasts.csv',['policy','threshold','baseline','metric'])
pd.DataFrame(summary,columns=['policy','threshold','n','completion','fallback','conditional_saving','conditional_peak','remaining']).to_csv(T/'adaptive_summary.csv',index=False)
print('Recovery contrasts complete',flush=True)
