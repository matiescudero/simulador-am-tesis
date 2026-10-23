# -*- coding: utf-8 -*-
"""Prepares the temporal validation data (protocolo_validacion_temporal.md): daily 60+ natural-cause deaths in the
34 simulated comunas, ERA5 daily inputs, emulator heat index and Liljegren WBGT_max per day."""
import sys, time, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import SimConfig
from src.simulador.scenario.met_profile import make_wbgt_profile

SP = Path(__file__).parent
BANCO = ROOT / 'scenarios' / 'gran_santiago' / 'banco_v7'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
LO, HI = np.array([26.0, 15.0, 700.0]), np.array([38.0, 50.0, 1050.0])

# ── deaths ──
fp_deaths = SP / 'val_deaths.parquet'
if not fp_deaths.exists():
    cols = ['FECHA_DEF', 'EDAD_TIPO', 'EDAD_CANT', 'COD_COMUNA', 'DIAG1']
    parts = []
    for f in ['DEFUNCIONES_FUENTE_DEIS_1990_2023_CIFRAS_OFICIALES.csv', 'DEFUNCIONES_FUENTE_DEIS_2024_2026_23062026.csv']:
        for ch in pd.read_csv(ROOT / 'data' / 'egresos' / f, encoding='latin-1', sep=';', usecols=cols, chunksize=500_000,
                              dtype={'DIAG1': str}):
            ch = ch[(ch.EDAD_TIPO == 1) & (ch.EDAD_CANT >= 60) & ch.COD_COMUNA.isin(COMUNAS)]
            parts.append(ch)
    d = pd.concat(parts)
    d['fecha'] = pd.to_datetime(d.FECHA_DEF, errors='coerce')
    d = d[d.fecha.dt.year >= 1997]
    dg = d.DIAG1.fillna('').str.upper()
    natural = ~dg.str[0].isin(list('STVWXY')) & ~dg.str[:3].isin(['U07', 'U09', 'U10'])
    d = d[natural]
    d['age_g'] = pd.cut(d.EDAD_CANT, [60, 75, 85, 200], right=False, labels=['60-74', '75-84', '85+'])
    daily = d.groupby('fecha').size().rename('deaths').to_frame()
    for g, sub in d.groupby('age_g'):
        daily[f'deaths_{g}'] = sub.groupby('fecha').size()
    daily = daily.reindex(pd.date_range('1997-01-01', d.fecha.max()), fill_value=0).fillna(0)
    daily.index.name = 'fecha'
    daily.to_parquet(fp_deaths)
    print('deaths:', len(d), 'days:', len(daily), flush=True)
daily = pd.read_parquet(fp_deaths)

# ── ERA5 ──
fp_era = SP / 'val_era5.parquet'
if not fp_era.exists():
    cfg = SimConfig()
    frames = []
    for y0 in range(1996, 2027, 5):
        y1 = min(y0 + 4, 2026)
        end = f'{y1}-12-31' if y1 < 2026 else daily.index.max().strftime('%Y-%m-%d')
        url = ('https://archive-api.open-meteo.com/v1/archive'
               f'?latitude={cfg.site_lat}&longitude={cfg.site_lon}&start_date={y0}-01-01&end_date={end}'
               '&hourly=temperature_2m,relative_humidity_2m,shortwave_radiation&timezone=America%2FSantiago')
        h = json.load(urllib.request.urlopen(url, timeout=120))['hourly']
        frames.append(pd.DataFrame(h))
        print('ERA5', y0, y1, flush=True)
    h = pd.concat(frames)
    h['fecha'] = pd.to_datetime(h['time']).dt.normalize()
    era = h.groupby('fecha').agg(T_max=('temperature_2m', 'max'), T_min=('temperature_2m', 'min'),
                                 HR_min=('relative_humidity_2m', 'min'), Rs_max=('shortwave_radiation', 'max'))
    era.to_parquet(fp_era)
era = pd.read_parquet(fp_era)

# ── emulator (same pipeline as the benchmark: X standardized, PCA K=12, one GP per component) ──
design = pd.read_parquet(BANCO / 'design.parquet')[['T_max', 'HR_min', 'Rs_max']].values
ref = pd.read_parquet(ROOT / 'data' / 'processed' / 'censo' / 'manzanas_gran_santiago_sim.parquet', columns=['MANZENT'])
Y, n_ag = [], None
for i in range(len(design)):
    v = ref.merge(pd.read_parquet(BANCO / 'vectors' / f'risk_{i:03d}.parquet')[['MANZENT', 'n_agents', 'heat_mean']],
                  on='MANZENT', how='left').fillna(0.0)
    Y.append(v.heat_mean.values)
    n_ag = v.n_agents.values
Y = np.vstack(Y)
w = n_ag / n_ag.sum()
city_bank = Y @ w
sc = StandardScaler().fit(design)
pca = PCA(12).fit(Y)
W = pca.transform(Y)
gps = [GaussianProcessRegressor(ConstantKernel(1.0) * RBF([1.0] * 3) + WhiteKernel(1e-3), normalize_y=True,
                                n_restarts_optimizer=2, random_state=0).fit(sc.transform(design), W[:, c]) for c in range(12)]
print('bank city index range:', city_bank.min().round(1), city_bank.max().round(1), flush=True)

sm = era.index.month.isin([11, 12, 1, 2, 3])
e = era[sm].copy()
X = e[['T_max', 'HR_min', 'Rs_max']].values
Xc = np.clip(X, LO, HI)
e['clip_HR'] = (X[:, 1] != Xc[:, 1]); e['clip_Rs'] = (X[:, 2] != Xc[:, 2]); e['in_domain'] = (X[:, 0] >= LO[0]) & (X[:, 0] <= HI[0])
Wp = np.column_stack([g.predict(sc.transform(Xc)) for g in gps])
e['index'] = pca.inverse_transform(Wp) @ w

# WBGT_max in the sun (Liljegren), from the same daily inputs (not clipped: it is a closed-form formula)
cfg = SimConfig()
t0 = time.perf_counter()
e['wbgt_max'] = [float(np.max(make_wbgt_profile(t, hr, rs, cfg)[0])) for t, hr, rs in X]
print(f'WBGT {time.perf_counter() - t0:.0f}s', flush=True)

out = daily.join(e, how='inner')
out.to_parquet(SP / 'val_data.parquet')
print(out.describe().T.round(2).to_string())
print('in-domain days:', int(out.in_domain.sum()), 'of', len(out),
      '| HR clipped %:', round(100 * out.clip_HR.mean(), 1), '| Rs clipped %:', round(100 * out.clip_Rs.mean(), 1))
