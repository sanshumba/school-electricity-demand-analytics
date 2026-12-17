from pathlib import Path
import pandas as pd,numpy as np,json,zipfile,sys
O=Path('outputs'); T=O/'tables';T.mkdir(exist_ok=True)
f=pd.read_csv(O/'p0_sums.csv');cols=['mae','pinball','cov50','cov80','cov90','width50','width80','width90'];g=f.groupby(['protocol','model','population','stratum'])[['n']+cols].sum();g[cols]=g[cols].div(g.n,axis=0);g.to_csv(O/'p0_summary.csv')
s=pd.read_csv(O/'schedule_summary.csv');s.to_csv(O/'capacity_summary.csv',index=False)
# Separate slack by feasibility, school-day status and capacity.
parts=[]
for p in sorted((O/'schedule').glob('*.csv.gz')):
 d=pd.read_csv(p);parts.append(d.query("protocol=='P1' and policy=='neutral' and method=='cost' and tariff=='import_municipal'"))
d=pd.concat(parts);d.groupby(['school_day','capacity','feasible']).slack.agg(['size','mean','median','min','max']).to_csv(O/'slack_summary.csv')
rows=[]
for p in sorted((O/'recovery').iterdir()):
 r=pd.concat([pd.read_csv(x).query("protocol=='P1' and flexibility==0.1 and policy=='q50' and end==48 and mode=='forecast_cap' and fold>=4") for x in sorted(p.glob('recovery_*.csv.gz'))]);rows.append(dict(scenario=p.name,n=len(r),completion=r.complete.mean(),saving=r.loc[r.complete,'saving'].mean(),peak=r.loc[r.complete,'peak_reduction'].mean()))
pd.DataFrame(rows).to_csv(O/'tariff_factorial.csv',index=False)
for p in list(O.glob('*.csv'))+list((O/'recovery').glob('*/*summary.csv')):
 d=pd.read_csv(p);name='_'.join(p.relative_to(O).with_suffix('').parts);d.to_latex(T/(name+'.tex'),index=False,float_format='%.6f',escape=True)
counts={'prospective_grid_checkpoints':len(list((O/'grid').glob('*/*/*.npz'))),'retrospective_checkpoints':len(list((O/'p0').glob('*/*.csv.gz')))};counts['completed_grid_fits']=14*counts['prospective_grid_checkpoints'];counts['completed_retrospective_fits']=7*counts['retrospective_checkpoints'];(O/'completed_checkpoint_counts.json').write_text(json.dumps(counts,indent=2))
with zipfile.ZipFile('RERUN_RESULTS.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in list(O.rglob('*'))+list(Path('logs').glob('*'))+list(Path('data').glob('*.csv')):
  if p.is_file() and 'grid' not in p.parts and 'p0' not in p.parts:z.write(p)
print('Created RERUN_RESULTS.zip')
