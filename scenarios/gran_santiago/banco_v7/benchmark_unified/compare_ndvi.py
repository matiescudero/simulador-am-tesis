# -*- coding: utf-8 -*-
"""Before/after the air-temperature change: v6 model (city temperature + NDVI cooling) vs principal (hourly ERA5
bias + elevation lapse rate 12–20 h, no NDVI), plus the decomposition (bias only / elevation only) and sensitivities.
Two synthetic scenarios: the old case study (T 36.3, HR 37, Rs 950) and the realistic dry one (T 36.8, HR 21, Rs 1028)."""
import sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import SimConfig, UHI_BIAS_SINCA
from src.simulador.scenario.met_profile import make_wbgt_profiles_multiday
from src.simulador.scenario.heat_load import build_agents, run_multiday

manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'ndvi_mean', 'n_edad_60_mas', 'vuln_group'])
nmin, nmax = manz.ndvi_mean.min(), manz.ndvi_mean.max()
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet')
w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
lapse = lambda g, hrs=range(12, 21): tuple(g if h in hrs else 0.0 for h in range(24))
P = SimConfig.principal()
CFG = {'v6 sin NDVI': replace(SimConfig(), ndvi_alpha=0.0), 'v6 (antes)': SimConfig(), 'solo altitud': replace(SimConfig.principal(), uhi_bias_by_hour=(0.0,) * 24)}
CFG_OLD = {
    'v6 (antes)': SimConfig(),
    'principal': P,
    'solo sesgo horario': replace(P, uhi_beta_by_hour=(0.0,) * 24),
    'solo altitud': replace(P, uhi_bias_by_hour=(0.0,) * 24),
    'altitud −5 °C/km': replace(P, uhi_beta_by_hour=lapse(-0.005)),
    'altitud −8 °C/km': replace(P, uhi_beta_by_hour=lapse(-0.008)),
    'altitud todo el día': replace(P, uhi_beta_by_hour=lapse(-0.0065, range(24))),
}
SCEN = {'caso antiguo (36,3 °C, HR 37)': (36.25, 37.0, 950.0), 'día seco realista (36,8 °C, HR 21)': (36.81, 21.37, 1027.8)}
rows, ranks = [], {}
for sname, met in SCEN.items():
    for cname, cfg in CFG.items():
        prof = make_wbgt_profiles_multiday(*met, n_dias=3, config=cfg)
        a = build_agents(w, nmin, nmax, config=cfg, seed=5)
        _, _, days = run_multiday(a, prof, config=cfg, seed=5, snapshot_every=None)
        d = days[-1]
        c = d.groupby('CUT').agg(n=('heat_load', 'size'), heat=('heat_load', 'mean'))
        c['burden'] = c.n * c.heat / am.reindex(c.index)
        c['va'] = va.reindex(c.index)
        s = c.sort_values('va')
        ranks[(sname, cname)] = c.burden
        byv = d.groupby('vuln_group').heat_load.mean()
        rows.append(dict(escenario=sname, config=cname, calor_medio=d.heat_load.mean(),
                         vuln_alta=byv['alta'], vuln_baja=byv['baja'],
                         r_carga_vuln=np.corrcoef(c.burden, c.va)[0, 1],
                         brecha_top5_bottom5=s.burden.tail(5).mean() / s.burden.head(5).mean(),
                         max_min_comuna=c.burden.max() / c.burden.min()))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows)
from scipy.stats import spearmanr
R['spearman_vs_v6'] = [spearmanr(ranks[(r.escenario, 'v6 (antes)')], ranks[(r.escenario, r.config)])[0] for r in R.itertuples()]
pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
R.to_csv(ROOT / 'scenarios/gran_santiago/banco_v7/benchmark_unified/comparacion_temperatura_aire_ndvi.csv', index=False)
names = {13116: 'Lo Espejo', 13105: 'El Bosque', 13125: 'Quilicura', 13123: 'Providencia', 13132: 'Vitacura', 13114: 'Las Condes',
         13112: 'La Pintana', 13201: 'Puente Alto', 13115: 'Lo Barnechea', 13122: 'Peñalolén'}
k = 'día seco realista (36,8 °C, HR 21)'
t = pd.DataFrame({'v6': ranks[(k, 'v6 (antes)')], 'principal': ranks[(k, 'principal')]})
t['cambio_%'] = 100 * (t.principal / t.v6 - 1)
print('\nCarga por adulto mayor, día seco realista (comunas seleccionadas):')
print(t.loc[[c for c in names if c in t.index]].rename(index=names).round(1).to_string())
