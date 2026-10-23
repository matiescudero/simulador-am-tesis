# -*- coding: utf-8 -*-
"""Tree-planting scenario, step 1: base runs on the TRAINING heat-wave days (Jan-2019 and Dec-2022, 3 days each,
3 seeds), saving each agent's heat load. Used only to rank streets for the simulator-targeted strategy; all strategies
are evaluated on different days (Feb-2023, Jan/Feb-2024, Feb-2025). Crash-safe and resumable (one file per day × seed)."""
import os, sys, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion' / 'arbolado' / 'entrenamiento'
TRAIN = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10'}
SEEDS = [5, 11, 22]
G = {}


def tasks():
    return [((pd.Timestamp(f) + pd.Timedelta(days=k)).strftime('%Y-%m-%d'), s) for f in TRAIN.values() for k in range(3) for s in SEEDS]


def fname(t):
    return OUT / f'{t[0]}__s{t[1]}.parquet'


def done(t):
    try:
        pd.read_parquet(fname(t), columns=['heat_load']); return True
    except Exception:
        fname(t).unlink(missing_ok=True); return False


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
    G.update(era=era, w=pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet'),
             nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday)


def run_task(t):
    if done(t):
        return t, 'ya existía'
    date, seed = t
    base, era = G['base'], G['era']
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    cfg = replace(base, utc_offset_h=int(round(x.off.iloc[len(x) // 2])))
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](G['w'], G['nmin'], G['nmax'], config=cfg, seed=seed)
    day = G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]
    out = day[['agent_id', 'heat_load']].astype({'heat_load': 'float32'})
    tmp = fname(t).with_suffix('.tmp'); out.to_parquet(tmp); os.replace(tmp, fname(t))
    return t, 'ok'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in OUT.glob('*.tmp'):
        tmp.unlink()
    todo = [t for t in tasks() if not done(t)]
    print(f'tareas {len(tasks())} | pendientes {len(todo)}', flush=True)
    with Pool(int(os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap_unordered(run_task, todo), 1):
            print(f'{t}: {msg} | {i}/{len(todo)}', flush=True)
    print('LISTO', flush=True)
