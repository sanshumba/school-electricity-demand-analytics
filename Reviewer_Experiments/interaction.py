import numpy as np,pandas as pd,pathlib
O=pathlib.Path('reviewer_results');parts=[]
for f in sorted(pathlib.Path('outputs/schedule').glob('*.csv.gz')):
 d=pd.read_csv(f);parts.append(d[(d.protocol=='P1')&(d.tariff=='import_municipal')&(d.capacity=='all95')&(d.policy=='neutral')&d.method.isin(['cost','uniform'])])
d=pd.concat(parts);a=d.pivot(index=['school_id','date','school_day'],columns='method',values='peak_reduction');assert a.notna().all().all();a['delta']=a.uniform-a.cost;a=a.reset_index();schools=sorted(a.school_id.unique());dates=pd.date_range(a.date.min(),a.date.max()).strftime('%Y-%m-%d');rng=np.random.default_rng(20261216);m=[]
for s in ['no','yes']:
 g=a[a.school_day==s];x=g.pivot(index='school_id',columns='date',values='delta').reindex(index=schools,columns=dates);m.extend([x.fillna(0).to_numpy(),x.notna().to_numpy(float)])
ns,nt=m[0].shape;draw=[]
for _ in range(100):
 sw=rng.multinomial(ns,np.ones(ns)/ns,size=200);starts=rng.integers(nt,size=(200,int(np.ceil(nt/14))));ix=((starts[:,:,None]+np.arange(14))%nt).reshape(200,-1)[:,:nt];tw=np.array([np.bincount(i,minlength=nt) for i in ix]);tot=[((sw@x)*tw).sum(1) for x in m];draw.extend(tot[0]/tot[1]-tot[2]/tot[3])
v=np.asarray(draw);v=v[np.isfinite(v)];assert len(v)>=19000;point=m[0].sum()/m[1].sum()-m[2].sum()/m[3].sum();pd.DataFrame([dict(difference=point,low=np.quantile(v,.025),high=np.quantile(v,.975),valid_draws=len(v),family=1)]).to_csv(O/'school_day_interaction.csv',index=False)
