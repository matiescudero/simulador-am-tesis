import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('uhi_calibration.py', encoding='utf-8').read().split('# ── LST at stations')[0])   # T, anom, hot, hour, era, best
el = pd.read_csv('sinca_elev.csv').set_index('codigo').elev_m
z = el - el.mean()
print('\n=== ¿La altitud explica las diferencias entre estaciones? (tasa estándar −6,5 °C/km, SIN ajustar nada) ===')
print(' hora  var_explicada_por_altitud  rmse_con_altitud  rmse_sin_nada  pendiente_empírica(°C/km)')
for h in [9, 12, 14, 15, 16, 17, 18, 21, 3]:
    A = anom[hot & (hour == h)].mean(); A = A - A.mean()
    pred = -6.5 / 1000 * z.reindex(A.index)
    rm_alt, rm_0 = np.sqrt(np.mean((A - pred) ** 2)), np.sqrt(np.mean(A ** 2))
    slope = np.polyfit(z.reindex(A.index), A, 1)[0] * 1000
    print(f'  {h:3d}   {1 - rm_alt**2 / rm_0**2:+.2f}                       {rm_alt:.2f}              {rm_0:.2f}          {slope:+.1f}')
print('\n=== Alineación horaria: ciclo medio en días calurosos (hora local de verano) ===')
cyc = pd.DataFrame({'SINCA_media': T[hot].mean(axis=1).groupby(hour[hot]).mean(), 'ERA5': era.temperature_2m.reindex(T.index)[hot].groupby(hour[hot]).mean()})
print(cyc.round(1).T.to_string())
print('hora del máximo: SINCA', cyc.SINCA_media.idxmax(), '| ERA5', cyc.ERA5.idxmax(), '— hora del mínimo: SINCA', cyc.SINCA_media.idxmin(), '| ERA5', cyc.ERA5.idxmin())
