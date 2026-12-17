from tariff import prices as tariff_prices
import os
def prices(date): return tariff_prices(date,*os.environ.get("TARIFF_SCENARIO","import_municipal").split("_"))
import numpy as np,pandas as pd
from pathlib import Path
import statsmodels.formula.api as smf
from scipy.optimize import linprog
O=Path(os.environ.get('OUTPUT_DIR','outputs')); O.mkdir(exist_ok=True,parents=True)
d=pd.read_csv('data/P1.csv.gz',usecols=['timestamp','school_id','target','enhanced_kwh'],parse_dates=['timestamp']);d['date']=d.timestamp.dt.normalize();d['slot']=d.timestamp.dt.hour*2+d.timestamp.dt.minute//30;d['weekday']=d.timestamp.dt.day_of_week;d['positive']=d.target.where(d.target>0)
def save(x,path):
 p=O/path; tmp=p.with_name('tmp_'+p.name);x.to_csv(tmp,index=False);tmp.replace(p)
def bootstrap():
 r=pd.read_csv('wp2_raw_sensitivity/results.csv.gz');rng=np.random.default_rng(2026);rows=[]
 for pop,g in [('recorded',r),('positive',r[r.positive])]:
  for policy in ['oracle','neutral','aware']:
   for penalty in [0,1]:
    z=g[(g.policy==policy)&(g.penalty==penalty)]
    for metric in ['saving','peak_reduction','feasible','cap_violation']:
     w=z.pivot(index=['school_id','date'],columns='protocol',values=metric).astype(float);assert not w.isna().any().any()
     for a,b in [('P1','P0'),('P2','P0'),('P1','P2')]:
      v=(w[a]-w[b]).unstack(); x=v.to_numpy();valid=np.isfinite(x);x=np.nan_to_num(x);ns,nt=x.shape;draw=[]
      for _ in range(5000):
       si=rng.integers(ns,size=ns); starts=rng.integers(nt,size=int(np.ceil(nt/14)));ti=((starts[:,None]+np.arange(14))%nt).ravel()[:nt];ix=np.ix_(si,ti);n=valid[ix].sum();draw.append(x[ix].sum()/n if n else np.nan)
      lo,hi=np.nanquantile(draw,[.025,.975]);rows.append((pop,policy,penalty,metric,a,b,w.shape[0],(w[a]-w[b]).mean(),lo,hi))
 save(pd.DataFrame(rows,columns='population policy penalty metric a b n difference low high'.split()),'wp2_bootstrap.csv')
def recovery():
 rows=[]
 for fold in range(1,13):
  path=O/f'recovery_{fold:02}.csv.gz'
  if path.exists():continue
  origin=d.timestamp.min()+pd.Timedelta(days=180+14*(fold-1));tr=d[d.timestamp<origin];te=d[(d.timestamp>=origin)&(d.timestamp<origin+pd.Timedelta(days=14))];rows=[]
  for protocol,col in [('P0','enhanced_kwh'),('P1','target'),('P2','positive')]:
   qs=tr.groupby(['school_id','weekday','slot'])[col].quantile([.5,.95]).unstack();qs.columns=['q50','q95'];caps=tr.groupby('school_id')[col].quantile(.95)
   for (sid,date),g in te.join(qs,on=['school_id','weekday','slot']).groupby(['school_id','date']):
    g=g.sort_values('slot');full=g.target.to_numpy();cap=caps[sid];y=full[16:30];price=prices(date)[16:30]
    if len(full)!=48 or not np.isfinite(full).all():continue
    for f in [.1,.2,.3]:
     for policy in ['q50','q95']:
      q=g[policy].to_numpy();assert np.isfinite(q).all() and np.isfinite(cap);qw=q[16:30];upper=np.minimum(.1*cap,np.maximum(cap-(1-f)*qw,0));u=np.zeros(14);back=0.
      for t in range(14):
       required=max(0,back+f*qw[t:].sum()-upper[t+1:].sum());desired=back if price[t]<=min(price[t:])+1e-9 else required;desired=min(desired,max(required,.75*cap-(1-f)*qw[t]));u[t]=min(back,upper[t],max(0,desired));back+=f*y[t]-u[t]
      for end in [36,42,48]:
       for mode in ['forecast_cap','allocation_only']:
        left=back;v=np.zeros(end-30)
        for i,val in enumerate(q[30:end]):
         v[i]=min(left,.1*cap if mode=='allocation_only' else min(.1*cap,max(0,cap-val)));left-=v[i]
        load=full.copy();load[16:30]=(1-f)*y+u;load[30:end]+=v;assert abs(load.sum()+left-full.sum())<1e-7
        rows.append((fold,sid,date,protocol,bool((full>0).all()),f,policy,end,mode,back,left,left<1e-8,prices(date)@(full-load),full.max()-load.max(),bool(np.any(load[16:end]>cap+1e-8))))
  save(pd.DataFrame(rows,columns='fold school_id date protocol positive flexibility policy end mode initial_backlog remaining complete saving peak_reduction cap_violation'.split()),path.name);print('Recovery fold',fold,flush=True)
 r=pd.concat([pd.read_csv(O/f'recovery_{i:02}.csv.gz') for i in range(1,13)]);assert not r.duplicated(['fold','school_id','date','protocol','flexibility','policy','end','mode']).any();r['completed_saving']=r.saving.where(r.complete);r['completed_peak']=r.peak_reduction.where(r.complete);out=[]
 for pop,g in [('recorded',r),('positive',r[r.positive])]:
  s=g.groupby(['protocol','flexibility','policy','end','mode']).agg(n=('complete','size'),completion=('complete','mean'),remaining=('remaining','mean'),completed_saving=('completed_saving','mean'),completed_peak=('completed_peak','mean'),cap_violation=('cap_violation','mean')).reset_index();s['population']=pop;out.append(s)
 save(pd.concat(out),'recovery_summary.csv')
 # Historical selection, first three folds warmup; fixed 10% median comparator and immediate fallback.
 a=r[(r.end==48)&(r['mode']=='forecast_cap')].copy();out=[]
 for p,g in a.groupby('protocol'):
  for fold in range(4,13):
   h=g[g.fold<fold];t=g[g.fold==fold];stats=h.groupby(['school_id','flexibility','policy']).agg(completion=('complete','mean'),score=('completed_saving','mean')).reset_index()
   for sid,day in t.groupby('school_id'):
    for threshold in [.9,.95,.98,1.]:
     c=stats[(stats.school_id==sid)&(stats.completion>=threshold)&stats.score.notna()].sort_values(['score','flexibility','policy'],ascending=[False,True,True]);choice=day[(day.flexibility==c.iloc[0].flexibility)&(day.policy==c.iloc[0].policy)] if len(c) else day.drop_duplicates('date').assign(complete=True,initial_backlog=0.,remaining=0.,saving=0.,peak_reduction=0.,cap_violation=np.nan,flexibility=0.,policy='fallback');out.append(choice.assign(threshold=threshold))
 if out:save(pd.concat(out),'adaptive_choices.csv.gz')
def shock():
 a=d.groupby(['school_id','date']).agg(n=('target','count'),raw_sum=('target','sum'),raw_peak=('target','max'),positive_n=('positive','count'),positive_sum=('positive','sum'),positive_peak=('positive','max')).reset_index();p=pd.read_csv('inputs/daily_panel.csv',parse_dates=['date']);a=p.merge(a,on=['school_id','date'],validate='one_to_one');a['missing_fraction']=1-a.n/48;a['zero_fraction']=(a.n-a.positive_n)/48;save(a,'wp3_daily_audit.csv.gz');save(a.groupby('max_loadshedding_stage').agg(days=('n','size'),missing_fraction=('missing_fraction','mean'),zero_fraction=('zero_fraction','mean'),complete=('n',lambda x:(x==48).mean())).reset_index(),'wp3_stage_audit.csv');rows=[];fits=[]
 for pop,g in [('enhanced',a),('enhanced_matched',a[a.n==48]),('raw_complete',a[a.n==48]),('enhanced_positive_matched',a[a.positive_n==48]),('raw_positive_complete',a[a.positive_n==48]),('availability',a)]:
  g=g.copy().sort_values(['date','school_id']).reset_index(drop=True)
  if pop.startswith('raw'):g['daily_kwh']=g.raw_sum;g['peak_halfhour_kwh']=g.raw_peak
  outcomes=['missing_fraction','zero_fraction'] if pop=='availability' else ['daily_kwh','peak_halfhour_kwh']
  specs=[(y,k,r) for y in outcomes for k,r in [('season','high_loadshedding+severe_loadshedding+is_school_day+C(season)'),('month','high_loadshedding+severe_loadshedding+is_school_day+C(month)+C(weekday)'),('continuous','max_loadshedding_stage+is_school_day+C(month)+C(weekday)')]]
  if pop!='availability':specs.append(('daily_kwh','tariff','tariff_change_post_july_2023+high_loadshedding+severe_loadshedding+is_school_day+C(season)'))
  if pop=='enhanced':specs.append(('daily_cost_r','tariff','tariff_change_post_july_2023+high_loadshedding+severe_loadshedding+is_school_day+C(season)'))
  s=pd.factorize(g.school_id)[0];t=(g.date-g.date.min()).dt.days.to_numpy()
  for y,k,rhs in specs:
   m=smf.ols(y+'~'+rhs+'+C(school_id)',g,missing='raise').fit();fits.append((pop,y,k,m.nobs,m.rsquared,np.linalg.matrix_rank(m.model.exog),len(m.params)))
   methods=[('school','cluster',dict(groups=s)),('date','cluster',dict(groups=t)),('two_way','cluster',dict(groups=np.column_stack([s,t])))]+[(f'DK{lag}','hac-groupsum',dict(time=t,maxlags=lag,use_correction='cluster')) for lag in [7,14,28]]
   for name,typ,kw in methods:
    try:
     v=m.get_robustcov_results(cov_type=typ,use_t=False,**kw)
     for i,term in enumerate(m.model.exog_names):
      if term in ['high_loadshedding','severe_loadshedding','max_loadshedding_stage','tariff_change_post_july_2023','is_school_day']:rows.append((pop,y,k,name,term,v.params[i],v.bse[i],v.pvalues[i],*v.conf_int()[i],''))
    except Exception as e:rows.append((pop,y,k,name,'ERROR',np.nan,np.nan,np.nan,np.nan,np.nan,str(e)))
 save(pd.DataFrame(rows,columns='population outcome spec method term estimate se p low high error'.split()),'wp3_inference.csv');save(pd.DataFrame(fits,columns='population outcome spec n r2 rank parameters'.split()),'wp3_fit.csv')
if __name__=='__main__':
 import sys
 for stage in sys.argv[1:] or ['bootstrap','recovery','shock']:globals()[stage]()
