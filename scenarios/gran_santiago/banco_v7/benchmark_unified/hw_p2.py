# P2: do street trees cool the air at street level? (protocolo_heatwatch_flujo.md)
import numpy as np, pandas as pd, rasterio
from pathlib import Path
from scipy import stats
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
p = pd.read_csv('hw_af_points_elev.csv').dropna(subset=['elev'])
with rasterio.open(ROOT / 'data/processed/canopy/canopy_frac_3m_gran_santiago.tif') as s:
    arr = s.read(1); inv = ~s.transform; nod = s.nodata
print('raster copa', arr.shape, arr.dtype, 'nodata', nod)
c, r = inv * (p.x.values, p.y.values); r, c = np.floor(r).astype(int), np.floor(c).astype(int)
def window_mean(half):
    out = np.full(len(p), np.nan)
    for i, (ri, ci) in enumerate(zip(r, c)):
        w = arr[max(ri - half, 0):ri + half + 1, max(ci - half, 0):ci + half + 1]
        v = w[w != 255] if nod is None else w[w != nod]
        if v.size: out[i] = v.mean() / 100.0
    return out
for rad, half in [(30, 10), (50, 16), (100, 33)]:
    p[f'copa_{rad}'] = window_mean(half)
p['cell'] = (p.x // 1000).astype(int).astype(str) + '_' + (p.y // 1000).astype(int).astype(str)
p = p.dropna()
def fe_ols(y, X, g):
    d = pd.DataFrame(np.column_stack([y, X]), index=g)
    dm = d - d.groupby(level=0).transform('mean')
    Y, Xd = dm.iloc[:, 0].values, dm.iloc[:, 1:].values
    b = np.linalg.lstsq(Xd, Y, rcond=None)[0]; e = Y - Xd @ b
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    meat = np.zeros((Xd.shape[1], Xd.shape[1]))
    for _, idx in pd.Series(np.arange(len(Y))).groupby(np.asarray(g)).groups.items():
        sc = Xd[idx].T @ e[idx]; meat += np.outer(sc, sc)
    G = len(set(g)); k = Xd.shape[1] + G
    V = XtX_inv @ meat @ XtX_inv * G / (G - 1) * (len(Y) - 1) / (len(Y) - k)
    return b, np.sqrt(np.diag(V)), G
print(f'puntos: {len(p)}, celdas de 1 km: {p.cell.nunique()}, copa 50 m media {p.copa_50.mean():.3f} (p5–p95 {p.copa_50.quantile(.05):.2f}–{p.copa_50.quantile(.95):.2f})')
for rad in [50, 30, 100]:
    b, se, G = fe_ols(p.t.values, p[[f'copa_{rad}', 'elev']].values, p.cell.values)
    tcrit = stats.t.ppf(0.975, G - 1)
    tag = 'PRINCIPAL' if rad == 50 else 'sensibilidad'
    print(f'[{tag}] copa en ~{rad} m: {b[0]:+.2f} °C por 100% de copa  [IC 95%: {b[0]-tcrit*se[0]:+.2f}, {b[0]+tcrit*se[0]:+.2f}]'
          f'  | altitud dentro de celda {b[1]*1000:+.1f} °C/km')
    if rad == 50:
        ok = (b[0] + tcrit * se[0]) < 0
        print(f'   CRITERIO (coef negativo, IC excluye 0): {"SÍ → entra al escenario de arborización" if ok else "NO → los árboles solo dan sombra"}')
        print(f'   en la práctica: +10 puntos de copa en 50 m → {b[0]*0.10:+.2f} °C de aire')
# exploratory: without fixed effects (between-neighbourhood, confounded)
X = np.column_stack([np.ones(len(p)), p.copa_50, p.elev])
bb = np.linalg.lstsq(X, p.t.values, rcond=None)[0]
print(f'[exploratorio, sin efectos fijos] copa 50 m {bb[1]:+.2f} °C por 100%')
