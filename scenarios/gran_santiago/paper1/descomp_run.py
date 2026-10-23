# -*- coding: utf-8 -*-
"""Paper 1, claim C1 — per-agent runs for the exposure decomposition (definition fixed BEFORE running, see
protocolo_descomposicion.md). 15 real heat-wave days (5 events x 3 days) x 3 seeds, under five spatial heat fields:
  F0_alt        principal (elevation)
  F1_heatwatch, F2_altx3, F3_lst   alternative fields (mitigacion/arbolado/campos/campos_uhi_x.parquet)
  FLAT          no spatial hazard variation: uhi_x = 0 for everyone and route shade = walker mean
Saves agent_id, heat_load, walk_min, wbgt_walk_mean per run. Crash-safe and resumable (atomic files)."""
import os, sys, json, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ.pop('PROJ_LIB', None)
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'paper1' / 'descomp'
CAMPOS = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion' / 'arbolado' / 'campos'
EVENTS = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10', 'feb-2023': '2023-02-08',
          'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
SEEDS = [5, 11, 22]
FIELDS = ['F0_alt', 'F1_heatwatch', 'F2_altx3', 'F3_lst', 'FLAT']
BETA = -0.0065
G = {}


def fname(t):
    return OUT / t[0] / f'{t[1]}__s{t[2]}.parquet'


def ok(p):
    try:
        pd.read_parquet(p, columns=['heat_load']); return True
    except Exception:
        Path(p).unlink(missing_ok=True); return False


def init_worker():
    sys.path.insert(0, str(ROOT))
    from src.simulador.scenario.sim_config import SimConfig
    from src.simulador.scenario.met_profile import wbgt_profile_from_hourly
    from src.simulador.scenario.heat_load import build_agents, run_multiday
    era = pd.read_parquet(ROOT / 'data' / 'raw' / 'era5' / 'era5s_hourly_utc_1996_2026.parquet').set_index('time_utc')
    li = era.index.tz_localize('UTC').tz_convert('America/Santiago')
    era['off'] = [t.utcoffset().total_seconds() / 3600 for t in li]
    era.index = li.tz_localize(None)
    manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['ndvi_mean'])
    w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet')
    f = pd.read_parquet(CAMPOS / 'campos_uhi_x.parquet').set_index('agent_id').reindex(w.agent_id)
    om = json.load(open(CAMPOS / 'offmax.json'))
    om['F0_alt'] = float(np.ceil(np.abs(f.F0_alt).max() / 0.25) * 0.25 + 0.5)
    om['FLAT'] = 1.0
    G.update(era=era, w=w, f=f, om=om, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday, cache={})


def walkers_for(F):
    if F in G['cache']:
        return G['cache'][F]
    w = G['w'].copy()
    if F == 'FLAT':
        w['uhi_x'] = 0.0
        w['shade_route'] = w.shade_route.fillna(0).mean()
    else:
        w['uhi_x'] = G['f'][F].values / BETA
    G['cache'] = {F: w}
    return w


def run_task(t):
    if ok(fname(t)):
        return t, 'ya existía'
    F, date, seed = t
    base, era = G['base'], G['era']
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    cfg = replace(base, utc_offset_h=int(round(x.off.iloc[len(x) // 2])), uhi_offset_max=G['om'][F], exposure_thresholds=(22.0,))
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](walkers_for(F), G['nmin'], G['nmax'], config=cfg, seed=seed)
    day = G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]
    out = day[['agent_id', 'heat_load', 'walk_min', 'wbgt_walk_mean']].astype({'heat_load': 'float32', 'walk_min': 'float32', 'wbgt_walk_mean': 'float32'})
    fname(t).parent.mkdir(parents=True, exist_ok=True)
    tmp = fname(t).with_suffix('.tmp'); out.to_parquet(tmp); os.replace(tmp, fname(t))
    return t, 'ok'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in OUT.rglob('*.tmp'):
        tmp.unlink()
    dates = [(pd.Timestamp(f) + pd.Timedelta(days=k)).strftime('%Y-%m-%d') for f in EVENTS.values() for k in range(3)]
    todo = sorted(t for t in [(F, d, s) for F in FIELDS for d in dates for s in SEEDS] if not ok(fname(t)))
    print(f'pendientes {len(todo)}', flush=True)
    t0 = time.perf_counter()
    with Pool(int(os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap(run_task, todo, chunksize=9), 1):
            el = (time.perf_counter() - t0) / 60
            if i % 15 == 0 or i == len(todo):
                print(f'{t}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)
    print('LISTO', flush=True)
