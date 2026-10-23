# Step 3: the pre-registered test (protocolo_heatwatch.md)
import numpy as np, pandas as pd, rasterio
from pathlib import Path
from scipy.ndimage import uniform_filter
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
cells = pd.read_csv('hw_cells.csv').merge(pd.read_csv('hw_cells_covars.csv'), on=['cx', 'cy'])
def sample_smoothed(fp, px, scale=1.0):
    with rasterio.open(fp) as s:
        a = s.read(1, masked=True).astype('float64').filled(np.nan); tr = s.transform
    ok = np.isfinite(a) & (a != 255 if scale != 1.0 else True)
    cov = uniform_filter(ok.astype(float), size=px)
    sm = uniform_filter(np.where(ok, a, 0), size=px) / np.maximum(cov, 1e-6)
    sm[cov < 1e-6] = np.nan   # CORRECTION 2026-10-06: cells with no valid pixels were returned as 0 instead of missing
    r, c = rasterio.transform.rowcol(tr, cells.cx.values, cells.cy.values)
    r, c = np.clip(r, 0, sm.shape[0] - 1), np.clip(c, 0, sm.shape[1] - 1)
    return sm[r, c] * scale
cells['lst'] = sample_smoothed(ROOT / 'data/raw/lst_gran_santiago.tif', 11)
cells['canopy'] = sample_smoothed(ROOT / 'data/processed/canopy/canopy_frac_3m_gran_santiago.tif', 33, 1 / 100)   # ~100 m
cells['block'] = (cells.cx // 3000).astype(int).astype(str) + '_' + (cells.cy // 3000).astype(int).astype(str)
rng = np.random.default_rng(0)

def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + [np.asarray(x, float) for x in X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b
    return b, 1 - r.var() / y.var()

def boot(d, f, B=1000):
    blocks = d.block.unique(); g = {k: v.index.values for k, v in d.groupby('block')}
    return np.array([f(d.loc[np.concatenate([g[k] for k in rng.choice(blocks, len(blocks))])]) for _ in range(B)])

for p in ['af', 'am', 'pm']:
    d = cells[(cells.periodo == p)].dropna(subset=['elev', 'lst']).reset_index(drop=True)
    d['anom'] = d.t - d.t.mean(); y = d.anom.values; z = d.elev.values - d.elev.mean()
    b_e, r2_e = ols(y, [z]); _, r2_l = ols(y, [d.lst]); _, r2_m = ols(y, [d.modis.fillna(d.modis.mean())])
    _, r2_el = ols(y, [z, d.lst])
    slope_ci = np.percentile(boot(d, lambda s: ols(s.anom.values - s.anom.mean(), [s.elev.values])[0][1] * 1000), [2.5, 97.5])
    d_r2 = boot(d, lambda s: ols(s.anom.values, [s.elev, s.lst])[1] - ols(s.anom.values, [s.elev])[1])
    rmse_fixed = np.sqrt(np.mean((y - (-0.0065 * z)) ** 2)); rmse_null = y.std()
    tag = 'PRINCIPAL' if p == 'af' else 'descriptivo'
    print(f'\n===== {p} ({tag}) | {len(d)} celdas de 500 m | rango de T entre celdas: {d.t.min():.1f}–{d.t.max():.1f} °C (DE {y.std():.2f}) =====')
    print(f'  pendiente con la altitud: {b_e[1]*1000:+.1f} °C/km  [IC 95% bootstrap por bloques de 3 km: {slope_ci[0]:+.1f}, {slope_ci[1]:+.1f}]')
    print(f'  R² altitud {r2_e:.2f} | R² LST Landsat {r2_l:.2f} | R² MODIS tarde {r2_m:.2f} | R² altitud+LST {r2_el:.2f} '
          f'(ΔR² {r2_el - r2_e:+.3f}, IC {np.percentile(d_r2, 2.5):+.3f} a {np.percentile(d_r2, 97.5):+.3f})')
    print(f'  RMSE tasa fija −6,5 °C/km: {rmse_fixed:.2f} vs sin nada {rmse_null:.2f}')
    if p == 'af':
        print('  --- predicciones fijadas ---')
        print(f'  1) pendiente en [−9, −4] con IC excluyendo 0: {"SÍ" if -9 <= b_e[1]*1000 <= -4 and slope_ci[1] < 0 else "NO"}')
        print(f'  2) R² LST < R² altitud y ΔR² < 0,05: {"SÍ" if r2_l < r2_e and (r2_el - r2_e) < 0.05 else "NO"}')
        print(f'  3) tasa fija mejor que sin nada: {"SÍ" if rmse_fixed < rmse_null else "NO"}')
        # exploratory: what explains the residual after elevation?
        res = y - (b_e[0] + b_e[1] * z)
        for v in ['lst', 'modis', 'canopy']:
            print(f'  [exploratorio] corr(residuo tras altitud, {v}) = {np.corrcoef(res, d[v].fillna(d[v].mean()))[0, 1]:+.2f}')
    d.to_csv(f'hw_cells_{p}_final.csv', index=False)
