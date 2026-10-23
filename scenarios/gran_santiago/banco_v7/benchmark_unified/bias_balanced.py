import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('uhi_calibration.py', encoding='utf-8').read().split("era = pd.read_parquet")[0])
T = T.copy(); T.index = T.index + pd.Timedelta(hours=4)
T = T[(T.index >= '2003-11-01') & (T.index < '2026-01-01')]
e = pd.read_parquet('era5s_hourly_utc_1996_2026.parquet').set_index('time_utc').temperature_2m
tz = 'America/Santiago'
loc = e.index.tz_localize('UTC').tz_convert(tz)
tmax = pd.Series(e.values, index=loc).groupby(loc.date).max()
cov = T.notna().groupby(T.index.year).mean()
print('Cobertura anual (fracción de horas con dato) por estación:')
print(cov.loc[[2004, 2008, 2012, 2016, 2019, 2022, 2024, 2025]].round(2).rename(columns=dict(zip(est.codigo, est.estacion))).to_string())
for label, keep in [('todas', list(T.columns)), ('panel balanceado (sin Cerrillos I, Independencia, Puente Alto)', ['D15', 'D18', 'D13', 'D17', 'D12', 'D14'])]:
    st = T[keep].reindex(e.index)
    ok = st.notna().all(axis=1) if 'balanceado' in label else st.notna().any(axis=1)
    anom = st[ok].mean(axis=1) - e[ok]
    lt = anom.index.tz_localize('UTC').tz_convert(tz)
    df = pd.DataFrame({'a': anom.values, 'h': lt.hour, 'm': lt.month, 'y': lt.year, 'tmax': pd.Index(lt.date).map(tmax).values})
    df = df[df.m.isin([11, 12, 1, 2, 3])]
    df['per'] = pd.cut(df.y, [2002, 2009, 2016, 2021, 2026], labels=['2003–09', '2010–16', '2017–21', '2022–25'])
    print(f'\n== {label}: sesgo por período (°C) ==')
    print(df[df.h.isin([7, 9, 10, 12, 15, 16, 18])].pivot_table(index='per', columns='h', values='a', aggfunc='mean').round(2).to_string())
