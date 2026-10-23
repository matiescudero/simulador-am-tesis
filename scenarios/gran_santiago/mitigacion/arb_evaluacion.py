# -*- coding: utf-8 -*-
"""Tree-planting scenario, step 3: evaluation on the TEST heat-wave days (Feb-2023, Jan/Feb-2024, Feb-2025; 3 days
each; 3 seeds). For each strategy × budget, the route shade of every affected OD pair is recomputed with the new canopy
(segments raised to 50%) and the day is simulated with the principal model. Only shade changes (air cooling by trees
is negligible: −0.56 °C per 100% canopy, Heat Watch P2). Crash-safe and resumable (one file per scenario × day × seed)."""
import os, sys, glob, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
A = D / 'arbolado'
OUT = A / 'evaluacion'
TEST = {'feb-2023': '2023-02-08', 'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
SEEDS = [5, 11, 22]
TARGET = 0.5
G = {}


def scenarios():
    sel = pd.read_parquet(A / 'seleccion.parquet')
    return ['base'] + sorted({f'{e}__{k}' for e, k in zip(sel.estrategia, sel.presupuesto_km)})


def build_deltas():
    """Per scenario: change in route shade for every affected OD pair (written once, atomically)."""
    fdir = A / 'delta_sombra'; fdir.mkdir(exist_ok=True)
    sel = pd.read_parquet(A / 'seleccion.parquet')
    T = pd.read_parquet(D / 'rutas' / 'tramos.parquet')
    todo = [s for s in scenarios() if s != 'base' and not (fdir / f'{s}.parquet').exists()]
    if not todo:
        return
    R = pd.concat([pd.read_parquet(f) for f in glob.glob(str(D / 'rutas' / 'bloque_*.parquet'))])
    ex = R[['origin_node', 'dest_node', 'route_length_m', 'edges']].explode('edges')
    ex['edges'] = ex.edges.astype(int)
    ex['calle'] = T.calle.values[ex.edges.values]
    ex['len'] = T.length.values[ex.edges.values]
    ex['can'] = T.canopy_frac.values[ex.edges.values]
    for s in todo:
        e, k = s.split('__')
        calles = set(sel[(sel.estrategia == e) & (sel.presupuesto_km == int(k))].calle)
        sub = ex[ex.calle.isin(calles)]
        d = (sub.len * (np.maximum(sub.can, TARGET) - sub.can)).groupby([sub.origin_node, sub.dest_node]).sum()
        d = (d / R.set_index(['origin_node', 'dest_node']).route_length_m.reindex(d.index)).rename('delta').reset_index()
        tmp = fdir / f'{s}.tmp'; d.to_parquet(tmp); os.replace(tmp, fdir / f'{s}.parquet')
        print(f'delta sombra {s}: {len(d):,} pares afectados, Δ media {d.delta.mean():.3f}', flush=True)


def tasks():
    return [(s, (pd.Timestamp(f) + pd.Timedelta(days=k)).strftime('%Y-%m-%d'), seed)
            for s in scenarios() for f in TEST.values() for k in range(3) for seed in SEEDS]


def fname(t):
    return OUT / f'{t[0]}__{t[1]}__s{t[2]}.parquet'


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
    w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet')
    w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
    G.update(era=era, w=w, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday, cache={})


def walkers_for(s):
    if s in G['cache']:
        return G['cache'][s]
    w = G['w']
    if s != 'base':
        d = pd.read_parquet(A / 'delta_sombra' / f'{s}.parquet')
        key = pd.MultiIndex.from_frame(w[['origin_node', 'dest_node']])
        delta = d.set_index(['origin_node', 'dest_node']).delta.reindex(key).fillna(0).values
        w = w.copy(); w['shade_route'] = np.clip(w.shade_route.fillna(0).values + delta, 0, 1)
    G['cache'] = {s: w}                                          # keep one scenario in memory per worker
    return w


def run_task(t):
    if done(t):
        return t, 'ya existía'
    s, date, seed = t
    base, era = G['base'], G['era']
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    cfg = replace(base, utc_offset_h=int(round(x.off.iloc[len(x) // 2])))
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](walkers_for(s), G['nmin'], G['nmax'], config=cfg, seed=seed)
    day = G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]
    g = day.groupby(['CUT', 'vuln_group', 'age_band']).heat_load.agg(['sum', 'size']).reset_index().rename(columns={'sum': 'heat_load', 'size': 'n'})
    g['escenario'], g['fecha'], g['semilla'] = s, date, seed
    tmp = fname(t).with_suffix('.tmp'); g.to_parquet(tmp); os.replace(tmp, fname(t))
    return t, 'ok'


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in list(OUT.glob('*.tmp')) + list((A / 'delta_sombra').glob('*.tmp') if (A / 'delta_sombra').exists() else []):
        tmp.unlink()
    build_deltas()
    todo = sorted([t for t in tasks() if not done(t)])          # sorted → each worker reuses the same scenario's walkers
    print(f'tareas {len(tasks())} | pendientes {len(todo)}', flush=True)
    t0 = time.perf_counter()
    with Pool(int(os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap(run_task, todo, chunksize=9), 1):
            el = (time.perf_counter() - t0) / 60
            if i % 9 == 0 or i == len(todo):
                print(f'{t}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)
    print('LISTO', flush=True)
