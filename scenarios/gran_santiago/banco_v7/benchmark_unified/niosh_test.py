import sys, warnings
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
w = pd.read_parquet(ROOT/'artifacts/gran_santiago_1a1_v7/walkers.parquet')
prof = make_wbgt_profiles_multiday(36.25, 37.0, 950.0, n_dias=3, config=SimConfig())
a = build_agents(w, nmin, nmax, config=SimConfig(), seed=5)
print('1) por defecto:', round(run_multiday(a, prof, config=SimConfig(), seed=5, snapshot_every=None)[2][-1].heat_load.mean(), 3), '(esperado 116.517)')
P = SimConfig.principal()
b = build_agents(w, nmin, nmax, config=P, seed=5)
print('2) principal — velocidad (m/min) y umbral (°C WBGT) por edad:')
print(b.groupby('age_band')[['walk_speed_m_min', 'wbgt_umbral']].first().round(2).to_string())
