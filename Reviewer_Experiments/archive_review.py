import pathlib,zipfile,sys,numpy as np,pandas as pd
from forecast_base import Q,QC,loss
O=pathlib.Path('reviewer_results');O.mkdir(exist_ok=True);D=pd.read_csv('data/P1.csv.gz',parse_dates=['timestamp']);keys=['school_id','timestamp'];D=D.set_index(keys);rows=[]
with zipfile.ZipFile(sys.argv[1]) as z:
 for name in z.namelist():
  if not name.endswith('.csv.gz') or not name.startswith('outputs/wp1/'):continue
  a=pd.read_csv(z.open(name),compression='gzip',parse_dates=['timestamp']);a=a.set_index(keys);assert a.index.is_unique;d=D.reindex(a.index);assert d.enhanced_kwh.notna().all();p=a[QC].to_numpy();y=d.raw_kwh.to_numpy();e=d.enhanced_kwh.to_numpy();ok=np.isfinite(y)&(y>=0)
  for target,t in [('recorded',y),('enhanced',e)]:
   v=t[ok];b=p[ok];rows.append([name.split('/')[2],int(a.fold.iloc[0]),target,len(v),abs(v-b[:,3]).sum(),loss(v,b).sum(),((v>=b[:,1])&(v<=b[:,5])).sum(),(b[:,5]-b[:,1]).sum()])
d=pd.DataFrame(rows,columns=['model','fold','target','n','mae','pinball','cov80','width80']);d.to_csv(O/'historical_p0_matched_sums.csv',index=False);g=d.groupby(['model','target']).sum(numeric_only=True);assert (g.n==415586).all(),g.n;cols=['mae','pinball','cov80','width80'];g[cols]=g[cols].div(g.n,axis=0);g[['n']+cols].to_csv(O/'historical_p0_matched_summary.csv')
