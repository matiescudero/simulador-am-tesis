# Bias stations − reanalysis: mixed Open-Meteo default series vs consistent ERA5-Seamless; stability 2003–2016 vs 2017–2025.
# Local clock hour via the official America/Santiago time zone.
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('uhi_calibration.py', encoding='utf-8').read().split("era = pd.read_parquet")[0])      # T (station series, raw clock), est, load()
T = T.copy(); T.index = T.index + pd.Timedelta(hours=4)                                        # SINCA clock is UTC−4 (found before) → UTC
T = T[(T.index >= '2003-11-01') & (T.index < '2026-01-01')]
tz = 'America/Santiago'
series = {'mezcla (por defecto)': pd.read_parquet('era5_hourly_utc_2003_2025.parquet'),
          'ERA5-Seamless': pd.read_parquet('era5s_hourly_utc_1996_2026.parquet')}
out = {}
for name, e in series.items():
    e = e.set_index('time_utc').temperature_2m
    loc = e.index.tz_localize('UTC').tz_convert(tz)
    tmax = pd.Series(e.values, index=loc).groupby(loc.date).max()
    st = T.reindex(e.index)
    anom = st.sub(e, axis=0)
    ltime = anom.index.tz_localize('UTC').tz_convert(tz)
    df = pd.DataFrame({'anom': anom.mean(axis=1).values, 'hour': ltime.hour, 'month': ltime.month,
                       'year': ltime.year, 'tmax': pd.Index(ltime.date).map(tmax).values}).dropna()
    df = df[df.month.isin([11, 12, 1, 2, 3])]
    df['periodo'] = np.where(df.year <= 2016, '2003–2016', '2017–2025')
    df['tipo'] = pd.cut(df.tmax, [-50, 26, 30, 50], labels=['fresco <26', 'templado 26–30', 'caluroso ≥30'], right=False)
    out[name] = df
    print(f'\n===== {name}: sesgo medio estaciones − reanálisis (°C), por hora local =====')
    t = df[df.hour.isin([7, 9, 10, 12, 15, 16, 18, 20])].pivot_table(index=['tipo', 'periodo'], columns='hour', values='anom', aggfunc='mean')
    print(t.round(2).to_string())
    d = df.groupby(['periodo']).apply(lambda g: g[g.hour.isin([15, 16])].anom.mean())
    print('   tarde (15–16 h), todos los días: ' + ' | '.join(f'{k}: {v:+.2f}' for k, v in d.items()) + f'   → salto 2017: {d.iloc[1] - d.iloc[0]:+.2f} °C')
pd.to_pickle(out, 'bias_compare.pkl')
