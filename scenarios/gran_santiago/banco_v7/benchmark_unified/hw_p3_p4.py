# P3 (level on the real day) and P4 (spatial humidity) — protocolo_heatwatch_flujo.md
import sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import SimConfig, UHI_BIAS_SINCA, UHI_Z_REF_M
from src.simulador.scenario.met_profile import wbgt_liljegren
era = pd.read_parquet('era5_hourly_utc_2003_2025.parquet').set_index('time_utc')
era.index = era.index - pd.Timedelta(hours=3)                      # local summer time
day = era.loc['2024-01-20']
cells = pd.read_csv('hw_cells.csv').merge(pd.read_csv('hw_cells_covars.csv'), on=['cx', 'cy'])
bias = np.array(UHI_BIAS_SINCA)
print('ERA5 20-ene-2024 (hora local): T', day.temperature_2m.round(1).tolist()[5:21])
print('\n===== P3: nivel de temperatura en el día real =====')
for p, h in [('am', 6.5), ('af', 15.5), ('pm', 19.5)]:
    c = cells[cells.periodo == p]
    t_era = np.interp(h, np.arange(24), day.temperature_2m.values)
    b = np.interp(h, np.arange(24), bias)
    lapse = -0.0065 if 12 <= h <= 20 else 0.0
    preds = {'(a) ERA5 crudo': np.full(len(c), t_era), '(b) + sesgo SINCA': np.full(len(c), t_era + b),
             '(c) + sesgo + altitud': t_era + b + lapse * (c.elev.values - UHI_Z_REF_M)}
    print(f'-- {p} {h:.1f} h: Heat Watch media de celdas {c.t.mean():.2f} °C (n={len(c)})')
    for k, v in preds.items():
        e = v - c.t.values
        r = np.corrcoef(v, c.t)[0, 1] if np.std(v) > 0 else float('nan')
        print(f'   {k:24s} sesgo {e.mean():+.2f}  RMSE {np.sqrt(np.mean(e**2)):.2f}  r {r:+.2f}')
    if p == 'af':
        ea, eb = abs(t_era - c.t.mean()), abs(t_era + b - c.t.mean())
        print(f'   CRITERIO |sesgo b| < |sesgo a| en la tarde: {"SÍ" if eb < ea else "NO"} ({eb:.2f} vs {ea:.2f})')

print('\n===== P4: variación espacial de la humedad (tarde) =====')
g = gpd.read_file(ROOT / 'data/raw/heatwatch/traverses/santiago-chile_af_trav.shp').to_crs(32719)
a, bb = 17.27, 237.7
gam = np.log(np.clip(g.rh, 1, 100) / 100) + a * g.t_c / (bb + g.t_c)
g['td'] = bb * gam / (a - gam)
g['cx'] = (g.geometry.x // 500) * 500 + 250; g['cy'] = (g.geometry.y // 500) * 500 + 250
tdc = g.groupby(['cx', 'cy']).agg(td=('td', 'mean'), n=('td', 'size')).reset_index().query('n >= 10')
tdc = tdc.merge(cells[cells.periodo == 'af'][['cx', 'cy', 'elev', 't']], on=['cx', 'cy'])
sd = tdc.td.std()
print(f'punto de rocío por celda: media {tdc.td.mean():.1f} °C, DE entre celdas {sd:.2f} °C, p5–p95 {tdc.td.quantile(.05):.1f}–{tdc.td.quantile(.95):.1f}')
print(f'corr(rocío, altitud) {np.corrcoef(tdc.td, tdc.elev)[0,1]:+.2f} | corr(rocío, T) {np.corrcoef(tdc.td, tdc.t)[0,1]:+.2f}')
cfg = SimConfig()
T0 = float(np.interp(15.5, np.arange(24), day.temperature_2m.values)); RH0 = float(np.interp(15.5, np.arange(24), day.relative_humidity_2m.values))
Rs0 = float(np.interp(15.5, np.arange(24), day.shortwave_radiation.values)); W0 = float(np.interp(15.5, np.arange(24), day.wind_speed_10m.values)) / 3.6
es = lambda t: 6.112 * np.exp(a * t / (bb + t))
td0 = bb * (np.log(RH0 / 100) + a * T0 / (bb + T0)) / (a - (np.log(RH0 / 100) + a * T0 / (bb + T0)))
out = []
for dtd in [-sd, 0, sd]:
    rh = 100 * es(td0 + dtd) / es(T0)
    out.append(float(wbgt_liljegren([T0], [rh], [Rs0], [15.5], cfg, wind=[W0], date='2024-01-20')[0]))
print(f'WBGT a las 15:30 (T {T0:.1f}, HR {RH0:.0f}%): rocío −1DE {out[0]:.2f} | medio {out[1]:.2f} | +1DE {out[2]:.2f}  → ±{(out[2]-out[0])/2:.2f} °C')
print(f'CRITERIO variación < 0,2 °C: {"SÍ: se mantiene punto de rocío uniforme" if (out[2]-out[0])/2 < 0.2 else "NO: evaluar incorporarlo"}')
# reference: WBGT change for ±1 DE of air temperature between cells (same approach)
sdT = cells[cells.periodo == 'af'].t.std(); rhT = lambda t: 100 * es(td0) / es(t)
wt = [float(wbgt_liljegren([T0 + d], [rhT(T0 + d)], [Rs0], [15.5], cfg, wind=[W0], date='2024-01-20')[0]) for d in [-sdT, sdT]]
print(f'(referencia) WBGT por ±1 DE de temperatura del aire entre celdas ({sdT:.2f} °C): ±{(wt[1]-wt[0])/2:.2f} °C')
