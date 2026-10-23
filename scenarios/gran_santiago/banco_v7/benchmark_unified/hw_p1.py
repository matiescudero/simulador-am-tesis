# P1: is the one-day Heat Watch map representative of typical hot days? (protocolo_heatwatch_flujo.md)
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, rasterio
from scipy.ndimage import uniform_filter
exec(open('uhi_calibration.py', encoding='utf-8').read().split('\nrows = []')[0])     # anom, hot, hour, est
HW = ROOT / 'data' / 'raw' / 'heatwatch' / 'rasters'
el = pd.read_csv('sinca_elev.csv').set_index('codigo').elev_m.reindex(est.codigo)
hours = {'am': [6, 7], 'af': [15, 16], 'pm': [19, 20]}
def hw_at_stations(period):
    with rasterio.open(HW / f'santiago-chile_{period}_temp_c.tif') as s:
        a = s.read(1, masked=True).astype('float64').filled(np.nan); tr = s.transform
    ok = np.isfinite(a)
    sm = uniform_filter(np.where(ok, a, 0), size=31) / np.maximum(uniform_filter(ok.astype(float), size=31), 1e-6)   # ~150 m radius
    r, c = rasterio.transform.rowcol(tr, est.utm_e.values, est.utm_n.values)
    return pd.Series(sm[r, c], index=est.codigo.values)
def loso(A, pred_fn):
    err = []
    for i in range(len(A)):
        k = np.arange(len(A)) != i
        err.append(A.values[i] - pred_fn(k, i))
    return np.sqrt(np.mean(np.square(err)))
for p, hrs in hours.items():
    A = anom[hot & np.isin(hour, hrs)].mean().reindex(est.codigo)
    H = hw_at_stations(p); Ha = H - H.mean(); z = el - el.mean()
    null = loso(A, lambda k, i: A.values[k].mean())
    elev = loso(A, lambda k, i: A.values[k].mean() - 0.0065 * (z.values[i] - z.values[k].mean()))
    hw1 = loso(A, lambda k, i: A.values[k].mean() + (H.values[i] - H.values[k].mean()))
    def hwfit(k, i):
        X = np.column_stack([np.ones(k.sum()), H.values[k]]); b = np.linalg.lstsq(X, A.values[k], rcond=None)[0]
        return b[0] + b[1] * H.values[i]
    hwf = loso(A, hwfit)
    print(f'== {p} (estaciones {hrs[0]}–{hrs[1]} h) | r(HW, estaciones)={np.corrcoef(Ha, A)[0,1]:+.2f}  r(altitud, estaciones)={np.corrcoef(z, A)[0,1]:+.2f}'
          f'  r(HW, altitud)={np.corrcoef(Ha, z)[0,1]:+.2f}')
    print(f'   RMSE LOSO: sin nada {null:.2f} | altitud −6,5 fija {elev:.2f} | HW pendiente 1 {hw1:.2f} | HW pendiente ajustada {hwf:.2f}')
    print('   ' + '  '.join(f'{c}:{a:+.1f}/{h:+.1f}' for c, a, h in zip(est.codigo, A.values - A.mean(), Ha.values)) + '   (estación/HW, anomalías)')
    if p == 'af':
        print(f'   CRITERIO: HW (pendiente 1) mejor que altitud en la tarde → {"SÍ: HW pasa a campo principal" if hw1 < elev else "NO: altitud se mantiene principal"}')
