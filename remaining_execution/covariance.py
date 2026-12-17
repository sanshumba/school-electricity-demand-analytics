import pandas as pd,numpy as np,statsmodels.formula.api as smf,sys,pathlib
root=pathlib.Path(sys.argv[1]); a=pd.read_csv(root/'outputs/wp3_daily_audit.csv.gz',parse_dates=['date']);rows=[];fits=[];audit=[]
def run():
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
     cov=np.asarray(v.cov_params()); eig=np.linalg.eigvalsh((cov+cov.T)/2); tol=1e-10*max(1,np.abs(eig).max()); audit.append((pop,y,k,name,eig.min(),eig.max(),int((eig < -tol).sum()),int((np.diag(cov)<0).sum())))
     for i,term in enumerate(m.model.exog_names):
      if term in ['high_loadshedding','severe_loadshedding','max_loadshedding_stage','tariff_change_post_july_2023','is_school_day']:rows.append((pop,y,k,name,term,v.params[i],v.bse[i],v.pvalues[i],*v.conf_int()[i],''))
    except Exception as e:rows.append((pop,y,k,name,'ERROR',np.nan,np.nan,np.nan,np.nan,np.nan,str(e)))
 pd.DataFrame(audit,columns=['population','outcome','spec','method','min_eigenvalue','max_eigenvalue','negative_eigenvalues','negative_diagonal']).to_csv(root/'additional_checks/covariance_audit.csv',index=False)
 pd.DataFrame(rows,columns='population outcome spec method term estimate se p low high error'.split()).to_csv(root/'additional_checks/regression_recheck.csv',index=False)
run()
