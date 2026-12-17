import pandas as pd,zipfile,re
from pathlib import Path
s=Path(__file__).with_name('main.tex').read_text(); z=zipfile.ZipFile(__import__('sys').argv[1])
for title,file,family in [('Direct comparisons:', 'results/direct_forecast.csv',24),('All 18 tie-breaking','results/tie_break.csv',18),('Fourteen non-identical','results/tariff_contrasts.csv',18),('Adaptive contrasts on','reviewer_results/adaptive_contrasts_21.csv',21)]:
 d=pd.read_csv(z.open(file)); assert (d.family==family).all() and (d.valid_draws==20000).all(); cols=['difference','low','high']; omitted=0
 if family==18 and 'tariff' in file:
  mask=(d[cols]==0).all(axis=1); omitted=mask.sum(); d=d[~mask]
 block=s.split('\\caption{'+title,1)[1].split('\\bottomrule',1)[0].split('\\endhead',1)[1]; rows=[x.strip().removesuffix('\\\\').strip().split(' & ') for x in block.splitlines() if ' & ' in x]; assert len(rows)==len(d),(title,len(rows),len(d)); errors=[]
 for i,(r,(_,a)) in enumerate(zip(rows,d.iterrows())):
  for v,k in zip(r[-3:],cols):
   ok=abs(a[k])<1e-8 if 'approx' in v else abs(float(v)-a[k])<=0.00005000001
   if not ok: errors.append((i,k,v,a[k]))
 print(title,len(rows),len(rows)*3,'omitted',omitted,'errors',errors)
