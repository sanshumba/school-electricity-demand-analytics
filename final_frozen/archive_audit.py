import zipfile,pandas as pd,numpy as np
z=zipfile.ZipFile(__import__('sys').argv[1]); q=['q05','q10','q25','q50','q75','q90','q95']; a=pd.concat([pd.read_csv(z.open(n),compression='gzip') for n in z.namelist() if n.startswith('outputs/depth5/P1/pooled/') and n.endswith('.gz')]); a=a[a.eligible_recorded]; y=a.raw_kwh.to_numpy(); x=a[q].to_numpy(); print('n',len(a),'duplicate keys',a.duplicated(['school_id','timestamp']).sum(),'crossing',np.any(np.diff(x,axis=1)<0,axis=1).sum());
for name,b in [('stored',x),('sorted',np.sort(x,axis=1)),('clipped',np.maximum(x,0)),('both',np.maximum(np.sort(x,axis=1),0))]:
 e=y[:,None]-b; t=np.array([.05,.1,.25,.5,.75,.9,.95]); print(name,np.abs(e[:,3]).mean(),np.maximum(t*e,(t-1)*e).mean(),((y>=b[:,1])&(y<=b[:,5])).mean(),(b[:,5]-b[:,1]).mean())
