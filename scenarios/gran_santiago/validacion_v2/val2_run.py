# -*- coding: utf-8 -*-
"""Temporal validation v2 — exposure run (protocolo_validacion_temporal_v2.md, with amendment 1). One simulated day per
date (Nov–Mar 1997–2026), principal model (SimConfig.principal()), layer v7. Output per day × comuna × age band: exact
principal index (heat_load), degree-minutes over each absolute WBGT threshold 20–32 °C, walkers, walking minutes and
WBGT-minutes.

Crash-safe: the unit of work is one calendar month (~30 days, ~5 min); each month is written to a temporary file and
renamed only when complete, so a power cut loses at most the months in progress. Re-running the script skips finished
months and discards unreadable files."""
import os, sys, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
SP = Path(__file__).parent
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
THR = tuple(np.round(np.arange(20, 32.01, 0.5), 1))
TZ = 'America/Santiago'
MONTHS = (11, 12, 1, 2, 3)
G = {}                                                          # per-worker cache


def tasks():
    out = []
    for y in range(1996, 2027):
        for m in MONTHS:
            first = pd.Timestamp(y, m, 1)
            if pd.Timestamp('1997-01-01') <= first <= pd.Timestamp('2026-03-01'):
                out.append((y, m))
    return out


def month_file(y, m):
    return OUT / f'mes_{y}_{m:02d}.parquet'


def is_done(y, m):
    fp = month_file(y, m)
    if not fp.exists():
        return False
    try:
        pd.read_parquet(fp, columns=['fecha'])
        return True
    except Exception:
        fp.unlink(missing_ok=True)                              # corrupt (e.g. power cut mid-write): redo
        return False


def init_worker():
    sys.path.insert(0, str(ROOT))
    from src.simulador.scenario.sim_config import SimConfig
    from src.simulador.scenario.met_profile import wbgt_profile_from_hourly
    from src.simulador.scenario.heat_load import build_agents, run_multiday
    era = pd.read_parquet(ROOT / 'data' / 'raw' / 'era5' / 'era5s_hourly_utc_1996_2026.parquet').set_index('time_utc')
    loc_idx = era.index.tz_localize('UTC').tz_convert(TZ)
    era['off'] = [t.utcoffset().total_seconds() / 3600 for t in loc_idx]
    era.index = loc_idx.tz_localize(None)
    manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['ndvi_mean'])
    w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet')
    w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
    G.update(era=era, w=w, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(),
             base=replace(SimConfig.principal(), exposure_thresholds=THR),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday)


def run_month(task):
    y, m = task
    if is_done(y, m):
        return task, 'ya existía'
    base, era, w = G['base'], G['era'], G['w']
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    hours = np.arange(h0, h1 + 1)
    cols = [f'dm_{t:.1f}' for t in THR]
    sums = cols + ['walk_min', 'wbgt_min', 'heat_load']
    rows = []
    for d in pd.date_range(pd.Timestamp(y, m, 1), pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)):
        x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
        if len(x) < 24:
            continue
        x = x.iloc[h0:h1 + 1]
        cfg = replace(base, utc_offset_h=int(round(x.off.iloc[len(x) // 2])))
        prof = G['profile'](hours, x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                            cfg, wind_h=x.wind_speed_10m.values / 3.6, date=d.strftime('%Y-%m-%d'))
        seed = int((d - pd.Timestamp('1990-01-01')).days)
        a = G['build'](w, G['nmin'], G['nmax'], config=cfg, seed=seed)
        day = G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]
        day['wbgt_min'] = day.wbgt_walk_mean.fillna(0) * day.walk_min
        g = day.groupby(['CUT', 'age_band'])[sums].sum()
        g['n'] = day.groupby(['CUT', 'age_band']).size()
        g = g.reset_index(); g['fecha'] = d
        g['T_max'] = float(x.temperature_2m.max())
        g['wbgt_sun_max'] = float(np.max(prof[len(cfg.uhi_offsets) // 2, 0]))
        rows.append(g)
    if not rows:
        return task, 'sin días'
    out = pd.concat(rows)
    out[sums] = out[sums].astype('float32')
    tmp = month_file(y, m).with_suffix('.tmp')
    out.to_parquet(tmp)
    os.replace(tmp, month_file(y, m))                           # atomic: the file exists only when complete
    return task, f'{len(rows)} días'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in OUT.glob('*.tmp'):
        tmp.unlink()                                            # leftovers from an interrupted run
    todo = [t for t in tasks() if not is_done(*t)]
    print(f'meses totales {len(tasks())} | pendientes {len(todo)}', flush=True)
    nproc = int(os.environ.get('NPROC', '8'))
    t0 = time.perf_counter()
    with Pool(nproc, initializer=init_worker) as pool:
        for i, (task, msg) in enumerate(pool.imap_unordered(run_month, todo), 1):
            el = (time.perf_counter() - t0) / 60
            print(f'{task[0]}-{task[1]:02d}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)
    print('LISTO', flush=True)
