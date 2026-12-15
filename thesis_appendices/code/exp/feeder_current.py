"""The feeder current quoted in Section III: the 5th to 95th percentile of PMU 2's phase
currents at the head of the B5 feeder, over all minutes and over weekday daytimes.

Written so that the quoted feeder current has a script behind it. Every 10th day of B5 is sampled and read at 1 Hz, which is ample
for a percentile. Run: ~/.venvs/epfl-pmu/bin/python -I feeder_current.py
"""
import glob, os, numpy as np, pyarrow.parquet as pq, pandas as pd, datetime
days=sorted(glob.glob(os.environ.get("EPFL_PROCESSED_PMU", "/mnt/16TB/EPFL-PMU/processed/pmu") + "/201[45]-*"))
days=[d for d in days if '2014-08'<=d[-10:]<='2015-08']
sel=days[::10]
alls=[]; wd=[]
for d in sel:
    f=glob.glob(d+'/pmu2__*.parquet')
    if not f: continue
    t=pq.read_table(f[0], columns=['ts_ms','ia_mag','ib_mag','ic_mag'])
    a=t.to_pandas()
    a=a.iloc[::50]                      # 1 Hz
    c=a[['ia_mag','ib_mag','ic_mag']].to_numpy(np.float32).ravel()
    c=c[np.isfinite(c)&(c>0)]
    alls.append(c)
    # weekday 07-17 UTC (roughly 09-19 local in summer)
    ts=pd.to_datetime(a.ts_ms, unit='ms', utc=True)
    m=(ts.dt.day_of_week<5)&(ts.dt.hour>=7)&(ts.dt.hour<17)
    cw=a.loc[m.to_numpy(),['ia_mag','ib_mag','ic_mag']].to_numpy(np.float32).ravel()
    cw=cw[np.isfinite(cw)&(cw>0)]
    wd.append(cw)
A=np.concatenate(alls); W=np.concatenate(wd)
print('days sampled', len(sel), 'samples all %.1fM weekday %.1fM'%(A.size/1e6, W.size/1e6))
print('ALL minutes      p5 %.2f p50 %.2f p95 %.2f A'%tuple(np.percentile(A,[5,50,95])))
print('weekday 07-17 UTC p5 %.2f p50 %.2f p95 %.2f A'%tuple(np.percentile(W,[5,50,95])))
