# -*- coding: utf-8 -*-
"""Summer vs normal-season behaviour of 60+ in the EOD 2012, and response to heat within summer.
Decision rules fixed BEFORE running:
 R1. If the weighted share of 60+ with >=1 walking trip (3 purposes, weekdays) in summer (Estival, Dec–Mar dates)
     differs from normal season by > 3 percentage points, or the mean walking departure hour differs by > 0.5 h,
     rebuild the behaviour tables with the summer factor (if the summer 60+ sample is >= 500 persons).
 R2. Heat response within summer weekdays: logistic walk ~ ERA5 T_max of the survey date (+ age band). If the
     slope is negative with 95% CI excluding 0, add heat avoidance to the model (or at least as a scenario);
     otherwise keep behaviour independent of the day's weather and state it."""
import pyodbc, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
warnings.filterwarnings('ignore')
PURPOSES = {'de salud': 'salud', 'de compras': 'compras', 'trámites': 'compras', 'buscar o dejar algo': 'compras',
            'recreación': 'social', 'visitar a alguien': 'social', 'buscar o dejar a alguien': 'social', 'comer o tomar algo': 'social'}
db = r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\EOD\EOD GRAN SANTIAGO\base_datos_eodStgo_2012\base_datos_eodStgo_2012.accdb'
cn = pyodbc.connect(r'DRIVER={Microsoft Access Driver (*.mdb, *.accdb)};DBQ=' + db)
per = pd.read_sql("""SELECT P.Hogar, P.Persona, (2012 - P.AnoNac) AS edad, P.Factor_LaboralNormal AS wn,
                     P.Factor_LaboralEstival AS we, H.Fecha AS fecha, H.Temporada AS temp, H.TipoDia AS tipo
                     FROM [Persona] AS P LEFT JOIN [Hogar] AS H ON P.Hogar = H.Hogar WHERE (2012 - P.AnoNac) >= 60""", cn)
trips = pd.read_sql("""SELECT V.Hogar, V.Persona, V.HoraIni AS hora, MA.Modo AS modo, P2.Proposito AS prop
                       FROM ([Viaje] AS V LEFT JOIN [Modo Agregado] AS MA ON V.ModoAgregado = MA.ID)
                       LEFT JOIN [Proposito] AS P2 ON V.Proposito = P2.Id""", cn)
trips['purpose'] = trips.prop.astype(str).str.strip().str.lower().map(PURPOSES)
walk3 = trips[trips.modo.astype(str).str.strip().eq('Caminata') & trips.purpose.notna()].copy()
walk3['h'] = pd.to_datetime(walk3.hora, errors='coerce').dt.hour + pd.to_datetime(walk3.hora, errors='coerce').dt.minute / 60
per['fecha'] = pd.to_datetime(per.fecha, errors='coerce')
per = per.merge(walk3.groupby(['Hogar', 'Persona']).size().rename('nw'), left_on=['Hogar', 'Persona'], right_index=True, how='left').fillna({'nw': 0})
per['walks'] = per.nw > 0
per['band'] = pd.cut(per.edad, [60, 70, 80, 200], right=False, labels=['60-69', '70-79', '80+']).astype(str)
normal = per[(per.temp == 1) & (per.tipo == 1) & per.wn.notna()].assign(w=lambda d: d.wn)
summer = per[(per.temp == 2) & (per.tipo == 1) & per.we.notna() & per.fecha.dt.month.isin([12, 1, 2, 3])].assign(w=lambda d: d.we)
print(f'60+ días hábiles: normal n={len(normal)} | verano (dic–mar) n={len(summer)}, fechas {summer.fecha.min().date()}–{summer.fecha.max().date()}')
for name, d in [('normal', normal), ('verano', summer)]:
    s = np.average(d.walks, weights=d.w)
    byb = d.groupby('band').apply(lambda g: np.average(g.walks, weights=g.w)).round(3).to_dict()
    wt = walk3.merge(d[['Hogar', 'Persona', 'w']], on=['Hogar', 'Persona'])
    hmean = np.average(wt.h.dropna(), weights=wt.loc[wt.h.notna(), 'w'])
    hist = (wt.groupby(wt.h.dropna().astype(int)).w.sum() / wt.w.sum()).reindex(range(6, 22)).fillna(0)
    print(f'{name:7s} camina {100*s:.1f}% | por edad {byb} | hora media de salida {hmean:.2f} | % salidas 11–17 h {100*hist.loc[11:16].sum():.0f}%')
# R2: heat response within summer
e = pd.read_parquet('era5_hourly_utc_2003_2025.parquet').set_index('time_utc'); e.index = e.index - pd.Timedelta(hours=3)
tx = e.temperature_2m.resample('D').max()
summer = summer.assign(tmax=summer.fecha.dt.normalize().map(tx))
print(f'T_max ERA5 de los días de encuesta en verano: {summer.tmax.min():.1f}–{summer.tmax.max():.1f}, días ≥30: {int((summer.drop_duplicates("fecha").tmax >= 30).sum())} de {summer.fecha.nunique()}')
X = pd.get_dummies(summer.band, drop_first=True).astype(float); X['tmax'] = summer.tmax; X = sm.add_constant(X)
m = sm.GLM(summer.walks.astype(float), X, family=sm.families.Binomial(), freq_weights=summer.w / summer.w.mean()).fit(cov_type='cluster', cov_kwds={'groups': summer.Hogar.values})
b, ci = m.params['tmax'], m.conf_int().loc['tmax'].values
print(f'R2: logit camina ~ T_max (+ edad): OR por +5 °C = {np.exp(5*b):.2f} [IC 95%: {np.exp(5*ci[0]):.2f}, {np.exp(5*ci[1]):.2f}]  (errores agrupados por hogar)')
