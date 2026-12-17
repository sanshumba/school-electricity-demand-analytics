import numpy as np,pandas as pd,zipfile,sys
from pathlib import Path
root=Path(__file__).parent
z=zipfile.ZipFile(sys.argv[1]); prefix='outputs/recovery/import_municipal/'
def read(n):return pd.read_csv(z.open(n),compression='gzip')
r=pd.concat([read(n) for n in z.namelist() if n.startswith(prefix+'recovery_') and n.endswith('.csv.gz')],ignore_index=True)
r=r[(r.protocol=='P1')&(r.end==48)&(r['mode']=='forecast_cap')]; f=r[(r.fold>=4)&(r.flexibility==.1)&(r.policy=='q50')]; g=read(prefix+'adaptive_choices.csv.gz');g=g[g.protocol=='P1']; keys=['school_id','date']; f=f.set_index(keys).sort_index(); assert f.index.is_unique
pol={('Adaptive',t):v.set_index(keys).sort_index() for t,v in g.groupby('threshold')}; c=[]
for fold in range(4,13):
 h=r[r.fold<fold].assign(score=lambda d:d.saving.where(d.complete)).groupby(['school_id','flexibility','policy']).agg(completion=('complete','mean'),score=('score','mean')).reset_index()
 for sid,day in r[r.fold==fold].groupby('school_id'):
  v=[]
  for t in [.9,.95,.98,1.]:
   a=h[(h.school_id==sid)&(h.completion>=t)&(h.score>1e-8)].sort_values(['score','flexibility','policy'],ascending=[False,True,True]); q=day[(day.flexibility==a.iloc[0].flexibility)&(day.policy==a.iloc[0].policy)] if len(a) else day.drop_duplicates('date').assign(complete=True,saving=0.,peak_reduction=0.)
   v.append(q.set_index(keys).sort_index())
  for q in v[1:]:pd.testing.assert_frame_equal(v[0][['complete','saving','peak_reduction']],q[['complete','saving','peak_reduction']])
  c.append(v[0])
pol[('Cost-aware',.9)]=pd.concat(c).sort_index(); assert len(f)==6287
for v in pol.values():assert v.index.equals(f.index) and v.complete.all()
print('All five completion vectors identical on',len(f),'school-days; fixed incomplete:',(~f.complete).sum())
imm=f.assign(complete=True,saving=0.,peak_reduction=0.); schools=f.index.get_level_values(0).unique(); dates=pd.date_range(f.index.get_level_values(1).min(),f.index.get_level_values(1).max()).strftime('%Y-%m-%d'); ns,nt=len(schools),len(dates)
def mat(s):return s.unstack().reindex(index=schools,columns=dates).fillna(0).to_numpy(float)
def parts(d,m):return (mat(d[m].where(d.complete,0)),mat(d.complete.astype(float))) if m!='complete' else (mat(d.complete.astype(float)),mat(pd.Series(1.,index=d.index)))
contrasts=[(name,t,b,m,v,w) for (name,t),v in pol.items() for b,w in [('Fixed',f),('Immediate',imm)] for m in ['saving','peak_reduction']];contrasts.append(('All adaptive',None,'Fixed','complete',next(iter(pol.values())),f)); assert len(contrasts)==21
rng=np.random.default_rng(20261217); arrays=[(*parts(v,m),*parts(w,m)) for _,_,_,m,v,w in contrasts]; out=[[] for _ in arrays]
for start in range(0,20000,200):
 sw=rng.multinomial(ns,np.ones(ns)/ns,size=200); starts=rng.integers(nt,size=(200,int(np.ceil(nt/14)))); ix=((starts[:,:,None]+np.arange(14))%nt).reshape(200,-1)[:,:nt]; tw=np.array([np.bincount(i,minlength=nt) for i in ix]); total=lambda x:((sw@x)*tw).sum(1)
 for j,(x,n,y,k) in enumerate(arrays):
  with np.errstate(divide='ignore',invalid='ignore'):out[j].extend(total(x)/total(n)-total(y)/total(k))
rows=[]
for (name,t,b,m,_,_), (x,n,y,k), a in zip(contrasts,arrays,out):
 a=np.array(a);a=a[np.isfinite(a)];assert len(a)>=19000;lo,hi=np.quantile(a,[.025/21,1-.025/21]);rows.append([name,t,b,m,len(f),x.sum()/n.sum()-y.sum()/k.sum(),lo,hi,len(a),21])
pd.DataFrame(rows,columns=['policy','threshold','baseline','metric','n','difference','low','high','valid_draws','family']).to_csv(root/'reviewer_results/adaptive_contrasts_21.csv',index=False)
