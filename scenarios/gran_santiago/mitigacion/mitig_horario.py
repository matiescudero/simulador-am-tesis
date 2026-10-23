# -*- coding: utf-8 -*-
"""Mitigation scenario: timing advisories. A fraction f of the walking trips that would depart between 12:00 and 17:59
(EOD 2012 departure weights, per purpose) is moved to the morning (07–10 h, proportionally to the original weights there)
or to the evening (19–20 h). Principal model, layer v7, the 15 real heat-wave days (5 events × 3 days), each day
simulated on its own (no carry-over), 3 seeds.

Crash-safe: one output file per (variant, day, seed), written atomically; re-running skips finished tasks.
Usage: python mitig_horario.py   (or double-click relanzar_horario.bat)"""
import os, sys, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion' / 'horario'
EVENTS = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10', 'feb-2023': '2023-02-08',
          'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
SEEDS = [5, 11, 22]
HOT, MORNING, EVENING = range(12, 18), range(7, 11), range(19, 21)
VARIANTS = {'base': (0.0, None), 'manana_25': (0.25, 'm'), 'manana_50': (0.5, 'm'), 'manana_100': (1.0, 'm'),
            'tarde_50': (0.5, 'e'), 'mixto_50': (0.5, 'me')}
G = {}


def shifted_weights(weights, hours, f, where):
    """Move a fraction f of the weight in HOT hours to the morning and/or evening hours (proportional to existing weights)."""
    out = {}
    hrs = list(hours)
    for purpose, w in weights.items():
        w = np.asarray(w, dtype=float).copy()
        hot = np.array([h in HOT for h in hrs]); moved = f * w[hot].sum(); w[hot] *= (1 - f)
        targets = [(MORNING, 0.5 if where == 'me' else 1.0)] if 'm' in where else []
        if 'e' in where:
            targets.append((EVENING, 0.5 if where == 'me' else 1.0))
        for rng_, share in targets:
            m = np.array([h in rng_ for h in hrs])
            base = w[m] if w[m].sum() > 0 else np.ones(m.sum())
            w[m] += moved * share * base / base.sum()
        out[purpose] = tuple(w)
    return out


def tasks():
    out = []
    for v in VARIANTS:
        for ev, first in EVENTS.items():
            for k in range(3):
                for s in SEEDS:
                    out.append((v, (pd.Timestamp(first) + pd.Timedelta(days=k)).strftime('%Y-%m-%d'), s))
    return out


def fname(t):
    return OUT / f'{t[0]}__{t[1]}__s{t[2]}.parquet'


def done(t):
    fp = fname(t)
    if not fp.exists():
        return False
    try:
        pd.read_parquet(fp, columns=['heat_load']); return True
    except Exception:
        fp.unlink(missing_ok=True); return False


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
    w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
    G.update(era=era, w=w, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday)


def run_task(t):
    if done(t):
        return t, 'ya existía'
    v, date, seed = t
    base, era = G['base'], G['era']
    f, where = VARIANTS[v]
    cfg = base if f == 0 else replace(base, dep_hour_weights=shifted_weights(base.dep_hour_weights, base.dep_hours, f, where))
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = cfg.day_start_min // 60, cfg.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    cfg = replace(cfg, utc_offset_h=int(round(x.off.iloc[len(x) // 2])))
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](G['w'], G['nmin'], G['nmax'], config=cfg, seed=seed)
    day = G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]
    g = day.groupby(['CUT', 'vuln_group', 'age_band']).heat_load.agg(['sum', 'size']).reset_index().rename(columns={'sum': 'heat_load', 'size': 'n'})
    g['variante'], g['fecha'], g['semilla'] = v, date, seed
    tmp = fname(t).with_suffix('.tmp'); g.to_parquet(tmp); os.replace(tmp, fname(t))
    return t, 'ok'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in OUT.glob('*.tmp'):
        tmp.unlink()
    todo = [t for t in tasks() if not done(t)]
    print(f'tareas {len(tasks())} | pendientes {len(todo)}', flush=True)
    t0 = time.perf_counter()
    with Pool(int(os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap_unordered(run_task, todo), 1):
            el = (time.perf_counter() - t0) / 60
            print(f'{t}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)
    print('LISTO', flush=True)
