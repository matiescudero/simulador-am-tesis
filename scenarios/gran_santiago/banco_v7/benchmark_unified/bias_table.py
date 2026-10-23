# Bias table (station − ERA5-Seamless, °C) by local hour × day type (ERA5-Seamless daily T_max bin), summers Nov–Mar
# 2003–2025, composition-robust: per-station offsets by hour are removed so the table refers to the average of the 9
# stations (whose mean elevation is UHI_Z_REF_M), whatever stations report at each hour.
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('uhi_calibration.py', encoding='utf-8').read().split("era = pd.read_parquet")[0])
T = T.copy(); T.index = T.index + pd.Timedelta(hours=4)
T = T[(T.index >= '2003-11-01') & (T.index < '2026-01-01')]
e = pd.read_parquet('era5s_hourly_utc_1996_2026.parquet').set_index('time_utc').temperature_2m
tz = 'America/Santiago'
loc = e.index.tz_localize('UTC').tz_convert(tz)
tmax = pd.Series(e.values, index=loc).groupby(loc.date).max()
A = T.reindex(e.index).sub(e, axis=0)
lt = A.index.tz_localize('UTC').tz_convert(tz)
L = A.stack().rename('a').reset_index().rename(columns={'level_0': 'time', 'level_1': 'est'})
L = L.rename(columns={L.columns[0]: 'time'})
ltime = pd.DatetimeIndex(L.time).tz_localize('UTC').tz_convert(tz)
L['h'] = ltime.hour; L['m'] = ltime.month; L['tmax'] = pd.Index(ltime.date).map(tmax).values
L = L[L.m.isin([11, 12, 1, 2, 3])].dropna()
BINS = [-50, 24, 26, 28, 30, 32, 50]; LAB = ['<24', '24–26', '26–28', '28–30', '30–32', '≥32']
L['bin'] = pd.cut(L.tmax, BINS, labels=LAB, right=False)
# station offset by hour (relative to the station mean), estimated over all summer hours
off = L.groupby(['est', 'h']).a.mean().unstack(); off = off - off.mean()
L['a_adj'] = L.a - off.stack().reindex(pd.MultiIndex.from_frame(L[['est', 'h']])).values
tab = L.pivot_table(index='bin', columns='h', values='a_adj', aggfunc='mean')
ndays = L.assign(d=ltime[L.index.map(lambda i: i) if False else slice(None)] if False else None).groupby('bin').apply(lambda g: g.time.dt.date.nunique() if hasattr(g.time, 'dt') else 0)
print('días por tipo:', L.groupby('bin').apply(lambda g: pd.to_datetime(g.time).dt.date.nunique()).to_dict())
pd.set_option('display.width', 250)
print(tab.round(2).to_string())
tab.to_csv('bias_table_era5s.csv')
# period sensitivity tables (for later)
for a, b in [(2003, 2012), (2013, 2025)]:
    Lp = L[pd.DatetimeIndex(L.time).year.isin(range(a, b + 1))]
    Lp.pivot_table(index='bin', columns='h', values='a_adj', aggfunc='mean').to_csv(f'bias_table_era5s_{a}_{b}.csv')
