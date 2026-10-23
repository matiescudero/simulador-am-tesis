# -*- coding: utf-8 -*-
"""Paper 1 — sensitivity to two parameters with NO documented source (protocolo_sens_supuestos.md, fixed before running):
  shade_transmittance (principal 0.15): T05 = 0.05, T30 = 0.30
  dwell_by_purpose (principal U(45,90)/U(25,50)/U(15,40) min): D05 = x0.5, D15 = x1.5
Runs (principal model otherwise):
  A) baseline on the 15 heat-wave days x 3 seeds, all four variants  -> burden per older adult, comuna gap
  B) tree scenario at 400 km on the 9 test days x 3 seeds, T05 and T30 only (shade benefit depends on transmittance):
     base, simulador, flujo, estatico, vulnerabilidad, aleatorio_1
Crash-safe and resumable (one atomic file per task)."""
import os, sys, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ.pop('PROJ_LIB', None)
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'paper1' / 'sens_supuestos'
ARB = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion' / 'arbolado'
HEAT = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10', 'feb-2023': '2023-02-08', 'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
TEST = {'feb-2023': '2023-02-08', 'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
SEEDS = [5, 11, 22]
VARIANTS = {'T05': dict(shade_transmittance=0.05), 'T30': dict(shade_transmittance=0.30), 'D05': dict(dwell=0.5), 'D15': dict(dwell=1.5)}
TREE = ['base', 'simulador__400', 'flujo__400', 'estatico__400', 'vulnerabilidad__400', 'aleatorio_1__400']
G = {}


def days(spec):
    return [(pd.Timestamp(f) + pd.Timedelta(days=k)).strftime('%Y-%m-%d') for f in spec.values() for k in range(3)]


def tasks():
    t = [(v, 'base', d, s) for v in VARIANTS for d in days(HEAT) for s in SEEDS]
    t += [(v, sc, d, s) for v in ['T05', 'T30'] for sc in TREE for d in days(TEST) for s in SEEDS if sc != 'base' or d not in days(HEAT)]
    return sorted(set(t))


def fname(t):
    return OUT / t[0] / f'{t[1]}__{t[2]}__s{t[3]}.parquet'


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
    w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
    G.update(era=era, w=w, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday, cache={})


def walkers_for(s):
    if s in G['cache']:
        return G['cache'][s]
    w = G['w']
    if s != 'base':
        d = pd.read_parquet(ARB / 'delta_sombra' / f'{s}.parquet')
        key = pd.MultiIndex.from_frame(w[['origin_node', 'dest_node']])
        delta = d.set_index(['origin_node', 'dest_node']).delta.reindex(key).fillna(0).values
        w = w.copy(); w['shade_route'] = np.clip(w.shade_route.fillna(0).values + delta, 0, 1)
    G['cache'] = {s: w}
    return w


def run_task(t):
    if ok(fname(t)):
        return t, 'ya existía'
    v, s, date, seed = t
    base, era = G['base'], G['era']
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    kw = dict(utc_offset_h=int(round(x.off.iloc[len(x) // 2])))
    par = VARIANTS[v]
    if 'shade_transmittance' in par:
        kw['shade_transmittance'] = par['shade_transmittance']
    if 'dwell' in par:
        kw['dwell_by_purpose'] = {k: (int(round(a * par['dwell'])), int(round(b * par['dwell']))) for k, (a, b) in base.dwell_by_purpose.items()}
    cfg = replace(base, **kw)
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](walkers_for(s), G['nmin'], G['nmax'], config=cfg, seed=seed)
    day = G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]
    g = day.groupby(['CUT', 'vuln_group']).heat_load.agg(['sum', 'size']).reset_index().rename(columns={'sum': 'heat_load', 'size': 'n'})
    g['variante'], g['escenario'], g['fecha'], g['semilla'] = v, s, date, seed
    fname(t).parent.mkdir(parents=True, exist_ok=True)
    tmp = fname(t).with_suffix('.tmp'); g.to_parquet(tmp); os.replace(tmp, fname(t))
    return t, 'ok'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in OUT.rglob('*.tmp'):
        tmp.unlink()
    todo = sorted((t for t in tasks() if not ok(fname(t))), key=lambda t: (t[0], t[1]))
    print(f'tareas {len(tasks())} | pendientes {len(todo)}', flush=True)
    t0 = time.perf_counter()
    with Pool(int(os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap(run_task, todo, chunksize=9), 1):
            el = (time.perf_counter() - t0) / 60
            if i % 27 == 0 or i == len(todo):
                print(f'{t}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)
    print('LISTO', flush=True)
