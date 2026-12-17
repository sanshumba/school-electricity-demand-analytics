from tariff import prices
import numpy as np,pandas as pd
from scipy.optimize import linprog
from pathlib import Path
D=pd.read_csv('data/P1.csv.gz',parse_dates=['timestamp']);D['slot']=D.timestamp.dt.hour*2+D.timestamp.dt.minute//30;D['weekday']=D.timestamp.dt.dayofweek;D['date']=D.timestamp.dt.normalize();D['positive']=D.target.where(D.target>0)
O=Path('outputs/schedule');O.mkdir(parents=True,exist_ok=True)
def solve(q,cap,b,price):
 upper=np.minimum(.1*cap,np.maximum(cap-q,0));n=len(q)
 if not np.isfinite(q).all() or not np.isfinite(cap) or np.any(q>cap+1e-9) or b>upper.sum()+1e-8:return {m:None for m in ['cost','uniform','lex','weighted025','weighted1']}
 bounds=list(zip(np.zeros(n),upper));r=linprog(price,A_eq=[np.ones(n)],b_eq=[b],bounds=bounds,method='highs');assert r.success;cost=r.fun
 # Equal allocation within each price tier, subject to upper bounds (water filling).
 u=np.zeros(n);left=b
 for tier in np.unique(price):
  ix=price==tier; amount=min(left,upper[ix].sum());lo=0.;hi=upper[ix].max()
  for _ in range(50):
   mid=(lo+hi)/2
   if np.minimum(upper[ix],mid).sum()<amount:lo=mid
   else:hi=mid
  u[ix]=np.minimum(upper[ix],hi);left-=amount
 assert abs(price@u-cost)<1e-6
 A=np.c_[np.eye(n),-np.ones(n)];eq=[np.r_[np.ones(n),0]];bounds2=bounds+[(0,None)];out={'cost':r.x,'uniform':u}
 for name,pen in [('lex',0),('weighted025',.25),('weighted1',1)]:
  if name=='lex': rr=linprog(np.r_[np.zeros(n),1],A_ub=np.vstack([A,np.r_[price,0]]),b_ub=np.r_[-q,cost+1e-8],A_eq=eq,b_eq=[b],bounds=bounds2,method='highs')
  else:rr=linprog(np.r_[price,pen],A_ub=A,b_ub=-q,A_eq=eq,b_eq=[b],bounds=bounds2,method='highs')
  assert rr.success;out[name]=rr.x[:n]
 return out
for f in range(1,13):
 path=O/f'{f:02}.csv.gz'
 if path.exists():continue
 o=D.timestamp.min()+pd.Timedelta(days=180+14*(f-1));tr=D[D.timestamp<o];te=D[D.timestamp.between(o,o+pd.Timedelta(days=14),inclusive='left') & D.slot.between(16,29)];rows=[]
 for p,col in [('P0','enhanced_kwh'),('P1','target'),('P2','positive')]:
  qs=tr.groupby(['school_id','weekday','slot'])[col].quantile([.5,.95]).unstack();qs.columns=['q50','q95'];win=tr[tr.slot.between(16,29)];school=win[win.schoolDay=='yes'];caps={'all95':tr.groupby('school_id')[col].quantile(.95),'window95':win.groupby('school_id')[col].quantile(.95),**{f'school{int(q*100)}':school.groupby('school_id')[col].quantile(q) for q in [.9,.95,.99]}}
  for (sid,date),g in te.join(qs,on=['school_id','weekday','slot']).groupby(['school_id','date']):
   g=g.sort_values('slot');y=g.target.to_numpy()
   if len(y)!=14 or not np.isfinite(y).all():continue
   winter=date.month in [6,7,8]
   for tariff in ['import_municipal','export_municipal','import_simplified','export_simplified']:
    price=prices(date,*tariff.split('_'))[16:30]
    for cn,cs in caps.items():
     cap=cs.get(sid,np.nan)
     for policy,q in [('oracle',.8*y),('neutral',.8*g.q50.to_numpy()),('aware',.8*g.q95.to_numpy())]:
      slack=np.minimum(.1*cap,np.maximum(cap-q,0)).sum()-.2*y.sum()
      for method,u in solve(q,cap,.2*y.sum(),price).items():
       load=y if u is None else .8*y+u;assert abs(load.sum()-y.sum())<1e-6
       if u is not None:assert np.all(q+u<=cap+1e-6) and np.all(u<=.1*cap+1e-6)
       rows.append([f,sid,date,p,g.schoolDay.iloc[0],tariff,cn,policy,method,cap,u is not None,price@y,price@(y-load),y.max(),y.max()-load.max(),np.any(y>cap+1e-7),np.any(load>cap+1e-7),np.mean(y>cap+1e-7),np.mean(load>cap+1e-7),slack])
 cols='fold school_id date protocol school_day tariff capacity policy method cap feasible baseline_cost saving baseline_peak peak_reduction baseline_violation violation baseline_interval_violation interval_violation slack'.split();r=pd.DataFrame(rows,columns=cols);assert not r.duplicated(cols[:9]).any();tmp=path.with_suffix('.tmp.gz');r.to_csv(tmp,index=False);tmp.replace(path);print('schedule',f,len(r),flush=True)
