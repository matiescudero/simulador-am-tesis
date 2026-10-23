# -*- coding: utf-8 -*-
"""Calibrates the intra-urban air-temperature anomaly against summer LST using SINCA stations.
Fixed beforehand: LST smoothed to ~300 m; anomaly = T_station − T_ERA5(city point) per hour; hot days = ERA5 daily
T_max ≥ 30 °C (local day); β_h by local hour; leave-one-station-out (LOSO) error; sensitivity to smoothing scale
(100/300/1000 m) and to the unknown datum of SINCA coordinates (WGS84 vs PSAD56)."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter
from pyproj import Transformer
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
SP = Path(__file__).parent
est = pd.read_csv(SP / 'sinca_estaciones.csv', sep=';')

# ── station series ──
def load(code, var):
    fp = ROOT / 'data' / 'raw' / 'sinca' / f'sinca_{code}_{var}.csv'
    if not fp.exists():
        return None
    d = pd.read_csv(fp, dtype={'fecha': str, 'hora': str})
    t = pd.to_datetime(d.fecha.str.zfill(6), format='%y%m%d') + pd.to_timedelta(d.hora.str.zfill(4).str[:2].astype(int), unit='h')
    return pd.Series(d.valor.values, index=t).groupby(level=0).mean()

T = pd.DataFrame({c: load(c, 'TEMP') for c in est.codigo}).sort_index()
RH = pd.DataFrame({c: load(c, 'RHUM') for c in est.codigo}).sort_index()
T = T.where((T > -10) & (T < 45)); RH = RH.where((RH > 0) & (RH <= 100))
era = pd.read_parquet(SP / 'era5_hourly_utc_2003_2025.parquet').set_index('time_utc')

# ── SINCA clock: find the offset (hours) that best aligns the station mean with ERA5 UTC ──
m = T.mean(axis=1).dropna()
best = max(range(0, 7), key=lambda k: np.corrcoef(m.values, era.temperature_2m.reindex(m.index + pd.Timedelta(hours=k)).values)[0, 1]
           if era.temperature_2m.reindex(m.index + pd.Timedelta(hours=k)).notna().all() else -1)
print(f'SINCA hora local = UTC − {best} h (máx. correlación con ERA5)')
T.index = T.index + pd.Timedelta(hours=best); RH.index = RH.index + pd.Timedelta(hours=best)     # → UTC
T = T[T.index.month.isin([12, 1, 2, 3])]; RH = RH.reindex(T.index)
e = era.reindex(T.index)
anom = T.sub(e.temperature_2m, axis=0)

# dew point anomaly (Magnus): is absolute humidity roughly uniform across the city?
def dew(t, rh):
    a, b = 17.62, 243.12
    g = np.log(np.clip(rh, 1, 100) / 100) + a * t / (b + t)
    return b * g / (a - g)
td_st = dew(T, RH); td_e = dew(e.temperature_2m.values[:, None], e.relative_humidity_2m.values[:, None])
td_anom = td_st - td_e

loc = T.index - pd.Timedelta(hours=3)                   # Chile summer time (UTC−3) for the "local hour"
hour = loc.hour
era_loc = era.copy(); era_loc.index = era_loc.index - pd.Timedelta(hours=3)
tmax_day = era_loc.temperature_2m.resample('D').max()
hot = pd.Index(loc.normalize()).map(tmax_day).values >= 30
print(f'horas de verano con datos: {len(T):,}; horas en días calurosos (ERA5 T_max ≥ 30): {hot.sum():,}')

# ── LST at stations, several smoothing scales and both datums ──
with rasterio.open(ROOT / 'data' / 'raw' / 'lst_gran_santiago.tif') as s:
    ls = s.read(1, masked=True).filled(np.nan).astype('float64'); tr = s.transform
valid = np.isfinite(ls)
def smooth(px):
    return uniform_filter(np.where(valid, ls, 0), size=px) / np.maximum(uniform_filter(valid.astype(float), size=px), 1e-6)
SM = {100: smooth(3), 300: smooth(11), 1000: smooth(33)}
xy = {'WGS84': (est.utm_e.values, est.utm_n.values)}
xy['PSAD56'] = Transformer.from_crs('EPSG:24879', 'EPSG:32719', always_xy=True).transform(est.utm_e.values, est.utm_n.values)
print('desplazamiento PSAD56→WGS84 (m):', np.round(np.hypot(xy['PSAD56'][0] - xy['WGS84'][0], xy['PSAD56'][1] - xy['WGS84'][1]).mean()))


def lst_at(scale, datum):
    r, c = rasterio.transform.rowcol(tr, *xy[datum])
    return pd.Series(SM[scale][r, c], index=est.codigo.values)


def fit(A, L):
    """A: mean anomaly per station at a given hour; L: LST per station. Returns β, R², LOSO RMSE, RMSE of 'no LST' model."""
    ok = A.notna() & L.notna(); A, L = A[ok], L[ok]
    X = np.column_stack([np.ones(len(L)), L - L.mean()])
    b = np.linalg.lstsq(X, A.values, rcond=None)[0]
    res = A.values - X @ b
    r2 = 1 - res.var() / A.values.var()
    loso, null = [], []
    for i in range(len(A)):
        k = np.arange(len(A)) != i
        bi = np.linalg.lstsq(X[k], A.values[k], rcond=None)[0]
        loso.append(A.values[i] - X[i] @ bi); null.append(A.values[i] - A.values[k].mean())
    return b[1], r2, np.sqrt(np.mean(np.square(loso))), np.sqrt(np.mean(np.square(null))), len(A)


rows = []
for scale in [100, 300, 1000]:
    for datum in ['WGS84', 'PSAD56']:
        L = lst_at(scale, datum)
        for h in range(24):
            sel = hot & (hour == h)
            A = anom[sel].mean()
            b, r2, rl, rn, n = fit(A, L)
            rows.append(dict(escala=scale, datum=datum, hora=h, beta=b, r2=r2, rmse_loso=rl, rmse_sin_lst=rn, n_est=n,
                             anom_media=float(A.mean()), td_anom_media=float(td_anom[sel].mean().mean())))
R = pd.DataFrame(rows)
R.to_csv(SP / 'uhi_calibracion.csv', index=False)
pd.set_option('display.width', 200)
print('\n===== Principal: LST 300 m, coordenadas tal como SINCA (WGS84), días calurosos =====')
print(R[(R.escala == 300) & (R.datum == 'WGS84')][['hora', 'anom_media', 'beta', 'r2', 'rmse_loso', 'rmse_sin_lst', 'td_anom_media', 'n_est']].round(2).to_string(index=False))
print('\n===== Sensibilidad (horas 10–18): β medio y mejora LOSO por escala y datum =====')
s = R[R.hora.between(10, 18)].groupby(['escala', 'datum']).agg(beta=('beta', 'mean'), r2=('r2', 'mean'),
                                                                 rmse_loso=('rmse_loso', 'mean'), rmse_sin_lst=('rmse_sin_lst', 'mean'))
print(s.round(3).to_string())
# ERA5 bias on hot days: daily max of each station vs ERA5 daily max
Tl = T.copy(); Tl.index = loc
tmx_st = Tl.resample('D').max(); tmx_e = tmax_day.reindex(tmx_st.index)
hd = tmx_e >= 30
print(f'\nSesgo ERA5 en días calurosos: T_max estación − T_max ERA5 (media por estación, °C):')
print((tmx_st[hd].sub(tmx_e[hd], axis=0)).mean().round(2).rename(dict(zip(est.codigo, est.estacion))).to_string())
