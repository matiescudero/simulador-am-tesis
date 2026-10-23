import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('uhi_calibration.py', encoding='utf-8').read().split('\nrows = []')[0])
P = pd.read_csv('lst_alternativas_estaciones.csv', index_col=0)
P['Altitud (referencia)'] = pd.read_csv('sinca_elev.csv').set_index('codigo').elev_m
def ev(A, x):
    A, x = A.align(x, join='inner'); X = np.column_stack([np.ones(len(x)), x - x.mean()])
    loso, null = [], []
    for i in range(len(A)):
        k = np.arange(len(A)) != i
        b = np.linalg.lstsq(X[k], A.values[k], rcond=None)[0]
        loso.append(A.values[i] - X[i] @ b); null.append(A.values[i] - A.values[k].mean())
    return np.corrcoef(A, x)[0, 1], np.sqrt(np.mean(np.square(loso))), np.sqrt(np.mean(np.square(null)))
windows = {'tarde 12–18 h': range(12, 19), 'mañana 8–11 h': range(8, 12), 'noche 0–5 h': range(0, 6)}
print('Correlación con la diferencia de temperatura del aire (estación − ERA5), días calurosos. LOSO: error prediciendo una')
print('estación escondida con las otras 8; "sin nada" = predecir el promedio de las otras 8. Mejor si LOSO < sin nada.\n')
for wname, hrs in windows.items():
    A = anom[hot & np.isin(hour, list(hrs))].mean()
    print(f'== {wname} ==')
    for c in P.columns:
        r, rl, rn = ev(A, P[c])
        print(f'   {c:34s} r = {r:+.2f}   LOSO {rl:.2f} vs sin nada {rn:.2f}  {"MEJOR" if rl < rn else "peor"}')
