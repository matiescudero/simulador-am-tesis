import sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import SimConfig
from src.simulador.scenario.met_profile import make_wbgt_profiles_multiday
from src.simulador.scenario.heat_load import build_agents, run_multiday
manz = pd.read_parquet(ROOT/'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['ndvi_mean'])
nmin, nmax = manz.ndvi_mean.min(), manz.ndvi_mean.max()
w = pd.read_parquet(ROOT/'artifacts/gran_santiago_1a1_v6/walkers.parquet')
def run(cfg):
    prof = make_wbgt_profiles_multiday(36.25, 37.0, 950.0, n_dias=3, config=cfg)
    a = build_agents(w, nmin, nmax, config=cfg, seed=5)
    return run_multiday(a, prof, config=cfg, seed=5, snapshot_every=None)[2]
d = run(SimConfig())
print(f'1) por defecto: {d[-1].heat_load.mean():.3f} (esperado 116.517)')
d2 = run(replace(SimConfig(), exposure_thresholds=tuple(np.arange(20, 32.01, 0.5))))
print(f'   con métricas extra: {d2[-1].heat_load.mean():.3f}')
a1 = d2[0]; m = a1.age_band == '60-69'
print(f'2) día 1, 60–69: heat_load vs dm_27.0 → diferencia máx {np.abs(a1.heat_load[m] - a1["dm_27.0"][m]).max():.2e}')
m8 = a1.age_band == '80+'
print(f'   día 1, 80+: heat_load vs dm_24.0 → diferencia máx {np.abs(a1.heat_load[m8] - a1["dm_24.0"][m8]).max():.2e}')
print(f'3) walk_min medio {a1.walk_min.mean():.1f} min | WBGT medio al caminar {a1.wbgt_walk_mean.mean():.2f} °C')
