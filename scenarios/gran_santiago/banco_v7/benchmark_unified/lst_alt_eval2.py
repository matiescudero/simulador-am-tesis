import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('lst_alt_eval.py', encoding='utf-8').read().split("windows = {")[0])
A = anom[hot & np.isin(hour, list(range(12, 19)))].mean()
z, m = P['Altitud (referencia)'].reindex(A.index), P['MODIS_tarde_dias_calurosos'].reindex(A.index)
print('corr MODIS tarde vs altitud entre estaciones:', round(np.corrcoef(z, m)[0, 1], 2))
X = np.column_stack([np.ones(9), z - z.mean(), m - m.mean()])
loso = []
for i in range(9):
    k = np.arange(9) != i
    b = np.linalg.lstsq(X[k], A.values[k], rcond=None)[0]; loso.append(A.values[i] - X[i] @ b)
print(f'altitud + MODIS: LOSO {np.sqrt(np.mean(np.square(loso))):.2f} (solo altitud 0.70, sin nada 0.98)')
# fixed-lapse-rate model (no fitted slope): anomaly = mean + (-6.5 °C/km)(z - mean z); LOSO = same predictor, intercept from other 8
pred = [A.drop(A.index[i]).mean() - 0.0065 * (z.iloc[i] - z.drop(z.index[i]).mean()) for i in range(9)]
print(f'altitud con tasa estándar fija (−6,5 °C/km, sin ajustar pendiente): LOSO {np.sqrt(np.mean((A.values - np.array(pred))**2)):.2f}')
