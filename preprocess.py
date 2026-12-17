import pandas as pd, numpy as np, zipfile, sys
from pathlib import Path

def build(g, exclude_zero=False):
    g=g.sort_values('timestamp').copy()
    raw=g.raw_kwh
    valid=raw.notna() & np.isfinite(raw) & (raw>=0)
    if exclude_zero: valid &= raw>0
    observed=raw.where(valid)
    # Prior observations only, with same half-hour slot preferred.
    slot=g.timestamp.dt.hour*2+g.timestamp.dt.minute//30
    prior=observed.groupby(slot).transform(lambda x:x.shift().expanding().median())
    fallback=observed.shift().expanding().median()
    g['target']=observed
    g['input_kwh']=observed.fillna(prior).fillna(fallback)
    g['input_imputed']=~valid & g.input_kwh.notna()
    for k in (1,2,48,336): g[f'lag{k}']=g.input_kwh.shift(k)
    for k in (48,336): g[f'roll{k}']=g.input_kwh.shift().rolling(k,min_periods=k).mean()
    return g

def main(path,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(path) as z:
        r=pd.read_csv(z.open('combined_raw.csv'),parse_dates=['timestamp']).rename(columns={'kWh':'raw_kwh'})
        e=pd.read_csv(z.open('combined_enhanced.csv'),parse_dates=['timestamp']).rename(columns={'kWh':'enhanced_kwh'})
    keys=['school_id','timestamp'];assert not r.duplicated(keys).any() and not e.duplicated(keys).any()
    d=e.merge(r,on=keys,how='left',validate='one_to_one',indicator=True).sort_values(keys)
    assert len(d)==928560 and (d._merge=='both').sum()==len(r)
    d['raw_present']=d._merge.eq('both');d['raw_zero']=d.raw_kwh.eq(0);d=d.drop(columns='_merge')
    assert d.groupby('school_id').timestamp.diff().dropna().eq(pd.Timedelta(minutes=30)).all()
    stats=[];folds=[]
    for name,zero in [('P1',False),('P2',True)]:
        parts=[]
        for sid,g in d.groupby('school_id'):
            a=build(g,zero); cut=len(g)//2
            b=build(g.iloc[:cut],zero)
            pd.testing.assert_frame_equal(a.iloc[:cut],b)
            parts.append(a)
        a=pd.concat(parts); assert a.target.notna().sum()==(a.raw_kwh.notna() & (a.raw_kwh>0 if zero else a.raw_kwh>=0)).sum()
        features=['lag1','lag2','lag48','lag336','roll48','roll336']; ready=a[features].notna().all(axis=1)
        stats.append(dict(protocol=name,rows=len(a),targets=a.target.notna().sum(),imputed_inputs=a.input_imputed.sum(),unfilled_inputs=a.input_kwh.isna().sum(),feature_ready=ready.sum(),prefix_tests=len(parts)))
        start=a.timestamp.min()+pd.Timedelta(days=180)
        for i in range(12):
            mask=a.timestamp.ge(start+pd.Timedelta(days=14*i)) & a.timestamp.lt(start+pd.Timedelta(days=14*(i+1)))
            folds.append(dict(protocol=name,fold=i+1,rows=mask.sum(),targets=(mask&a.target.notna()).sum(),eligible=(mask&ready&a.target.notna()).sum(),imputed_inputs=(mask&a.input_imputed).sum()))
        a.to_csv(out/f'{name}.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    pd.DataFrame(stats).to_csv(out/'summary.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
    print(pd.DataFrame(stats).to_string(index=False));print(pd.DataFrame(folds).groupby('protocol').sum(numeric_only=True).to_string())
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
