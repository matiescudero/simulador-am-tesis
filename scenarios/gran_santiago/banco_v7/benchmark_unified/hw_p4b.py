import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
exec(open('uhi_calibration.py', encoding='utf-8').read().split('\nrows = []')[0])   # td_anom, hot, hour
el = pd.read_csv('sinca_elev.csv').set_index('codigo').elev_m
hw = pd.read_csv('hw_cells.csv').merge(pd.read_csv('hw_cells_covars.csv'), on=['cx', 'cy'])
print('Pendiente del punto de rocío con la altitud (°C/km), días calurosos, SINCA 2003–2025:')
for h in [9, 12, 15, 16, 18]:
    A = td_anom[hot & (hour == h)].mean().reindex(el.index)
    ok = A.notna()
    s = np.polyfit(el[ok], A[ok], 1)[0] * 1000
    print(f'   {h:2d} h: {s:+.1f} °C/km  (r {np.corrcoef(el[ok], A[ok])[0,1]:+.2f}, n={ok.sum()})')
