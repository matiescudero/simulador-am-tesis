# -*- coding: utf-8 -*-
"""CEUS revision — shared machinery (protocolo_revision.md). One parameterised pipeline:
   mobility model (M0 principal, Mroute, Mdest) × exposure metric × hot-day behaviour × targeting rule × budget.
Selections: sel/{mob}__{metric}.parquet (rule, km, calle). Shade deltas: delta/{mob}/{rule}__{km}.parquet.
Training runs: train/{mob}__{metric}/{date}__s{seed}.parquet. Evaluation: eval/{mob}__{metric}__{behav}/{scen}__{date}__s{seed}.parquet.
All writes atomic; every stage resumable."""
import os, sys, glob, zlib
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
os.environ.pop('PROJ_LIB', None)
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
GS = ROOT / 'scenarios' / 'gran_santiago'
MIT = GS / 'mitigacion'
ARB = MIT / 'arbolado'
REV = GS / 'revision_ceus'
MOBS = {'M0': (ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet', MIT / 'rutas'),
        'Mroute': (REV / 'mob_Mroute' / 'walkers.parquet', REV / 'mob_Mroute' / 'rutas'),
        'Mdest': (REV / 'mob_Mdest' / 'walkers.parquet', REV / 'mob_Mdest' / 'rutas')}
ZERO = {'60-69': 0.0, '70-79': 0.0, '80+': 0.0}
METRICS = {'principal': {}, 'niosh15': dict(older_adult_decrement=1.5), 'niosh0': dict(older_adult_decrement=0.0),
           'u24': dict(threshold_mode='delta', wbgt_umbral_base=24.0, threshold_delta_by_age=ZERO),
           'u26': dict(threshold_mode='delta', wbgt_umbral_base=26.0, threshold_delta_by_age=ZERO),
           # ronda 3 (protocolo_ronda3.md): two-hour linear ramp at each end of the afternoon lapse rate instead of a step
           'ramp': dict(uhi_beta_by_hour=tuple(-0.0065 * {11: 0.5, 21: 0.5}.get(h, 1.0 if 12 <= h <= 20 else 0.0) for h in range(24)))}
BEHAV = {'none': {}, 'B1': {'areas_verdes': 0.08, 'comercio': 0.04}, 'B2': {'areas_verdes': 0.16, 'comercio': 0.08}}
TRAIN = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10'}
TEST = {'feb-2023': '2023-02-08', 'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
SEEDS, BUDGETS, TARGET = [5, 11, 22], [100, 200, 400], 0.5
G = {}


def days(spec):
    return [(pd.Timestamp(f) + pd.Timedelta(days=k)).strftime('%Y-%m-%d') for f in spec.values() for k in range(3)]


def save(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); df.to_parquet(tmp); os.replace(tmp, path)


def ok(path, col=None):
    try:
        pd.read_parquet(path, columns=[col] if col else None); return True
    except Exception:
        Path(path).unlink(missing_ok=True); return False


def exploded(mob):
    """Route segments of every OD pair of a mobility model, with street key, length and canopy."""
    T = pd.read_parquet(MIT / 'rutas' / 'tramos.parquet')
    R = pd.concat([pd.read_parquet(f, columns=['origin_node', 'dest_node', 'route_length_m', 'edges'])
                   for f in glob.glob(str(MOBS[mob][1] / 'bloque_*.parquet'))], ignore_index=True)
    ex = R.explode('edges').dropna(subset=['edges'])
    e = ex.edges.astype(int).values
    ex = ex.assign(calle=T.calle.values[e], len=T.length.values[e], can=T.canopy_frac.values[e]).drop(columns='edges')
    return T, R, ex


def take(order, km):
    c = order.length.cumsum() / 1000
    return order.calle[c <= km].tolist()


def build_deltas(mob, sel, R, ex):
    """Per (rule, km): change in route shade for each OD pair whose route uses selected streets."""
    out = REV / 'delta' / mob
    rl = R.set_index(['origin_node', 'dest_node']).route_length_m
    for (rule, km), g in sel.groupby(['rule', 'km']):
        fp = out / f'{rule}__{km}.parquet'
        if fp.exists():
            continue
        sub = ex[ex.calle.isin(set(g.calle))]
        d = (sub.len * (np.maximum(sub.can, TARGET) - sub.can)).groupby([sub.origin_node, sub.dest_node]).sum()
        save((d / rl.reindex(d.index)).rename('delta').reset_index(), fp)


# ── simulation workers ──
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
    G.update(era=era, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday, wcache={}, dcache={})


def walkers(mob):
    if mob not in G['wcache']:
        w = pd.read_parquet(MOBS[mob][0])
        w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
        G['wcache'] = {mob: w}
    return G['wcache'][mob]


def walkers_for(mob, scen, behav, date, seed):
    w = walkers(mob)
    if scen != 'base':
        key = (mob, scen)
        if key not in G['dcache']:
            d = pd.read_parquet(REV / 'delta' / mob / f'{scen}.parquet')
            idx = pd.MultiIndex.from_frame(w[['origin_node', 'dest_node']])
            G['dcache'] = {key: d.set_index(['origin_node', 'dest_node']).delta.reindex(idx).fillna(0).values}
        w = w.copy(); w['shade_route'] = np.clip(w.shade_route.fillna(0).values + G['dcache'][key], 0, 1)
    drop = BEHAV[behav]
    if drop:
        rng = np.random.default_rng(zlib.crc32(f'{date}-{seed}'.encode()))   # same trips removed for every rule
        u = rng.random(len(w))
        p = w.purpose_group_model.map(drop).fillna(0).values
        w = w[u >= p]
    return w


def simulate(mob, metric, behav, scen, date, seed):
    base, era = G['base'], G['era']
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    cfg = replace(base, utc_offset_h=int(round(x.off.iloc[len(x) // 2])), **METRICS[metric])
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](walkers_for(mob, scen, behav, date, seed), G['nmin'], G['nmax'], config=cfg, seed=seed)
    return G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]


def train_path(mob, metric, date, seed):
    return REV / 'train' / f'{mob}__{metric}' / f'{date}__s{seed}.parquet'


def run_train(t):
    mob, metric, date, seed = t
    fp = train_path(*t)
    if ok(fp, 'heat_load'):
        return t, 'ya existía'
    day = simulate(mob, metric, 'none', 'base', date, seed)
    save(day[['agent_id', 'heat_load']].astype({'heat_load': 'float32'}), fp)
    return t, 'ok'


def eval_path(mob, metric, behav, scen, date, seed):
    return REV / 'eval' / f'{mob}__{metric}__{behav}' / f'{scen}__{date}__s{seed}.parquet'


def run_eval(t):
    fp = eval_path(*t)
    if ok(fp, 'heat_load'):
        return t, 'ya existía'
    day = simulate(*t)
    g = day.groupby(['CUT', 'vuln_group']).heat_load.agg(['sum', 'size']).reset_index().rename(columns={'sum': 'heat_load', 'size': 'n'})
    save(g, fp)
    return t, 'ok'


def run_pool(fn, todo, label, nproc=None):
    import time
    from multiprocessing import Pool
    print(f'{label}: pendientes {len(todo)}', flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    with Pool(int(nproc or os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap(fn, todo, chunksize=9), 1):
            el = (time.perf_counter() - t0) / 60
            if i % 27 == 0 or i == len(todo):
                print(f'{label} {t}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)
