# -*- coding: utf-8 -*-
"""Tree-planting scenario, sensitivity to the spatial heat field (protocolo_campos_calor.md, fixed before running).
Fields (route-level afternoon air-temperature anomaly, applied 12-20 h through uhi_x = dT / -0.0065, level preserved):
  F1_heatwatch  Heat Watch afternoon map (length-weighted route mean; routes < 50% covered keep the elevation field)
  F2_altx3      elevation anomaly x 3 (stress test)
  F3_lst        z-score of route-mean Landsat LST x SD(F2) (stress test with the hot-spot-map pattern)
Stages: 0 build fields; 1 training runs under each field; 2 selection of the 'simulador_campo' strategy + shade deltas;
3 evaluation of ALL strategies under each field on the test days. Crash-safe and resumable (atomic files, one per task)."""
import os, sys, glob, json, time, warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ.pop('PROJ_LIB', None)
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
A = D / 'arbolado'
C = A / 'campos'
FIELDS = ['F1_heatwatch', 'F2_altx3', 'F3_lst']
TRAIN = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10'}
TEST = {'feb-2023': '2023-02-08', 'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}
SEEDS = [5, 11, 22]
BUDGETS = [100, 200, 400]
TARGET, BETA = 0.5, -0.0065
WALKERS = ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet'
G = {}


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); df.to_parquet(tmp); os.replace(tmp, path)


def ok(path):
    try:
        pd.read_parquet(path); return True
    except Exception:
        Path(path).unlink(missing_ok=True); return False


def exploded_routes():
    T = pd.read_parquet(D / 'rutas' / 'tramos.parquet')
    R = pd.concat([pd.read_parquet(f, columns=['origin_node', 'dest_node', 'route_length_m', 'edges'])
                   for f in glob.glob(str(D / 'rutas' / 'bloque_*.parquet'))], ignore_index=True)
    ex = R[['origin_node', 'dest_node', 'route_length_m', 'edges']].explode('edges').dropna(subset=['edges'])
    e = ex.edges.astype(int).values
    ex = ex.assign(calle=T.calle.values[e], len=T.length.values[e], can=T.canopy_frac.values[e], x=T.x.values[e], y=T.y.values[e],
                   edge=e).drop(columns='edges')
    return T, R, ex


# ───────────────────────── stage 0: fields ─────────────────────────
def build_fields(T, ex):
    out = C / 'campos_uhi_x.parquet'
    if ok(out):
        return
    import rasterio
    def sample(path):
        with rasterio.open(path) as src:
            v = np.array([s[0] for s in src.sample(zip(T.x.values, T.y.values))], dtype=float)
            nd = src.nodata
        v[~np.isfinite(v)] = np.nan
        if nd is not None and np.isfinite(nd):
            v[v == nd] = np.nan
        v[(v < -50) | (v > 90)] = np.nan
        return v
    hw = sample(ROOT / 'data/raw/heatwatch/rasters/santiago-chile_af_temp_c.tif')
    lst = sample(ROOT / 'data/raw/lst_gran_santiago.tif')
    print(f'tramos con Heat Watch: {np.isfinite(hw).mean():.1%} | con LST: {np.isfinite(lst).mean():.1%}', flush=True)
    key = ['origin_node', 'dest_node']
    def route_mean(v):
        x = ex[key + ['len']].assign(v=v[ex.edge.values])
        x['cov'] = np.where(np.isfinite(x.v), x.len, 0.0)
        x['vl'] = np.where(np.isfinite(x.v), x.v * x.len, 0.0)
        g = x.groupby(key)[['len', 'cov', 'vl']].sum()
        return (g.vl / g['cov'].replace(0, np.nan)).rename('mean'), (g['cov'] / g.len).rename('frac')
    hw_m, hw_f = route_mean(hw)
    lst_m, lst_f = route_mean(lst)
    w = pd.read_parquet(WALKERS, columns=['agent_id'] + key + ['uhi_x'])
    idx = pd.MultiIndex.from_frame(w[key])
    alt = BETA * w.uhi_x.fillna(0).values                               # principal field dT (°C, afternoon)
    m = alt.mean()
    # F1 Heat Watch: centred on covered walkers, level of the elevation field among them
    hwv, hwc = hw_m.reindex(idx).values, hw_f.reindex(idx).fillna(0).values
    cov = (hwc >= 0.5) & np.isfinite(hwv)
    f1 = alt.copy()
    f1[cov] = hwv[cov] - hwv[cov].mean() + alt[cov].mean()
    # F2 elevation x 3
    f2 = 3 * (alt - m) + m
    # F3 LST pattern scaled to SD(F2)
    lv = lst_m.reindex(idx).values
    good = np.isfinite(lv)
    f3 = f2.copy() * 0 + m
    f3[good] = (lv[good] - lv[good].mean()) / lv[good].std() * f2.std() + m
    res = pd.DataFrame({'agent_id': w.agent_id.values, 'F0_alt': alt, 'F1_heatwatch': f1, 'F2_altx3': f2, 'F3_lst': f3})
    print(f'caminantes con Heat Watch (>=50% de la ruta): {cov.mean():.1%} | con LST: {good.mean():.1%}', flush=True)
    print(res.drop(columns='agent_id').describe(percentiles=[.05, .5, .95]).round(2).to_string(), flush=True)
    print('correlaciones entre campos:\n' + res.drop(columns='agent_id').corr().round(2).to_string(), flush=True)
    save(res, out)


def offmax(F):
    with open(C / 'offmax.json') as fh:
        return json.load(fh)[F]


def write_offmax():
    res = pd.read_parquet(C / 'campos_uhi_x.parquet')
    om = {F: float(np.ceil(np.abs(res[F]).max() / 0.25) * 0.25 + 0.5) for F in FIELDS}
    with open(C / 'offmax.json', 'w') as fh:
        json.dump(om, fh)
    print('rango de desfases por campo (±°C):', om, flush=True)


# ───────────────────────── workers (stages 1 and 3) ─────────────────────────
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
    w = pd.read_parquet(WALKERS)
    w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)
    fields = pd.read_parquet(C / 'campos_uhi_x.parquet').set_index('agent_id')
    G.update(era=era, w=w, fields=fields, nmin=manz.ndvi_mean.min(), nmax=manz.ndvi_mean.max(), base=SimConfig.principal(),
             profile=wbgt_profile_from_hourly, build=build_agents, run=run_multiday, cache={})


def walkers_for(F, s):
    k = (F, s)
    if k in G['cache']:
        return G['cache'][k]
    w = G['w'].copy()
    w['uhi_x'] = G['fields'][F].reindex(w.agent_id).values / BETA
    if s != 'base':
        p = (C / F / 'delta_sombra' / f'{s}.parquet') if s.startswith('simulador_campo') else (A / 'delta_sombra' / f'{s}.parquet')
        d = pd.read_parquet(p)
        key = pd.MultiIndex.from_frame(w[['origin_node', 'dest_node']])
        delta = d.set_index(['origin_node', 'dest_node']).delta.reindex(key).fillna(0).values
        w['shade_route'] = np.clip(w.shade_route.fillna(0).values + delta, 0, 1)
    G['cache'] = {k: w}
    return w


def simulate(F, s, date, seed):
    base, era = G['base'], G['era']
    d = pd.Timestamp(date)
    x = era[(era.index >= d) & (era.index < d + pd.Timedelta(days=1))]
    h0, h1 = base.day_start_min // 60, base.day_end_min // 60
    x = x.iloc[h0:h1 + 1]
    cfg = replace(base, utc_offset_h=int(round(x.off.iloc[len(x) // 2])), uhi_offset_max=offmax(F))
    prof = G['profile'](np.arange(h0, h1 + 1), x.temperature_2m.values, x.relative_humidity_2m.values, x.shortwave_radiation.values,
                        cfg, wind_h=x.wind_speed_10m.values / 3.6, date=date)
    a = G['build'](walkers_for(F, s), G['nmin'], G['nmax'], config=cfg, seed=seed)
    return G['run'](a, [prof], config=cfg, seed=seed, snapshot_every=None)[2][0]


def train_path(t):
    return C / t[0] / 'entrenamiento' / f'{t[1]}__s{t[2]}.parquet'


def run_train(t):
    if ok(train_path(t)):
        return t, 'ya existía'
    day = simulate(t[0], 'base', t[1], t[2])
    save(day[['agent_id', 'heat_load']].astype({'heat_load': 'float32'}), train_path(t))
    return t, 'ok'


def eval_path(t):
    return C / t[0] / 'evaluacion' / f'{t[1]}__{t[2]}__s{t[3]}.parquet'


def run_eval(t):
    if ok(eval_path(t)):
        return t, 'ya existía'
    F, s, date, seed = t
    day = simulate(F, s, date, seed)
    g = day.groupby(['CUT', 'vuln_group', 'age_band']).heat_load.agg(['sum', 'size']).reset_index().rename(columns={'sum': 'heat_load', 'size': 'n'})
    g['campo'], g['escenario'], g['fecha'], g['semilla'] = F, s, date, seed
    save(g, eval_path(t))
    return t, 'ok'


def days(spec):
    return [(pd.Timestamp(f) + pd.Timedelta(days=k)).strftime('%Y-%m-%d') for f in spec.values() for k in range(3)]


# ───────────────────────── stage 2: selection ─────────────────────────
def select(F, R, ex, T):
    out = C / F / 'seleccion.parquet'
    if ok(out):
        return
    H = pd.concat([pd.read_parquet(f) for f in glob.glob(str(C / F / 'entrenamiento' / '*.parquet'))]).groupby('agent_id').heat_load.mean()
    w = pd.read_parquet(WALKERS, columns=['agent_id', 'origin_node', 'dest_node'])
    w['heat'] = w.agent_id.map(H).fillna(0)
    ph = w.groupby(['origin_node', 'dest_node']).heat.sum().rename('heat').reset_index()
    e = ex.merge(ph, on=['origin_node', 'dest_node'])
    e = e[e.heat > 0]
    expo = (e.heat * e.len / e.route_length_m).groupby(e.calle).sum()
    S = pd.read_parquet(A / 'tramos_calle.parquet')
    cand = S[S.gap > 0].copy()
    cand['expo_m'] = cand.calle.map(expo).fillna(0) / cand.length
    o = cand.assign(score=cand.expo_m * cand.gap).sort_values('score', ascending=False)
    c = o.length.cumsum() / 1000
    rows = [('simulador_campo', km, x) for km in BUDGETS for x in o.calle[c <= km]]
    SEL = pd.DataFrame(rows, columns=['estrategia', 'presupuesto_km', 'calle'])
    old = pd.read_parquet(A / 'seleccion.parquet')
    for km in BUDGETS:
        a = set(SEL[SEL.presupuesto_km == km].calle)
        for ref in ['flujo', 'simulador']:
            b = set(old[(old.estrategia == ref) & (old.presupuesto_km == km)].calle)
            print(f'[{F}] {km} km: coincidencia simulador_campo vs {ref}: {100 * len(a & b) / len(a):.0f}%', flush=True)
    # shade deltas for the new strategy
    for km in BUDGETS:
        calles = set(SEL[SEL.presupuesto_km == km].calle)
        sub = ex[ex.calle.isin(calles)]
        d = (sub.len * (np.maximum(sub.can, TARGET) - sub.can)).groupby([sub.origin_node, sub.dest_node]).sum()
        d = (d / R.set_index(['origin_node', 'dest_node']).route_length_m.reindex(d.index)).rename('delta').reset_index()
        save(d, C / F / 'delta_sombra' / f'simulador_campo__{km}.parquet')
    save(SEL, out)


def run_pool(fn, todo, label):
    print(f'{label}: pendientes {len(todo)}', flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    with Pool(int(os.environ.get('NPROC', '6')), initializer=init_worker) as pool:
        for i, (t, msg) in enumerate(pool.imap(fn, todo, chunksize=9), 1):
            el = (time.perf_counter() - t0) / 60
            if i % 27 == 0 or i == len(todo):
                print(f'{label} {t}: {msg} | {i}/{len(todo)} | {el:.1f} min, faltan ~{el / i * (len(todo) - i):.0f} min', flush=True)


if __name__ == '__main__':
    C.mkdir(parents=True, exist_ok=True)
    for tmp in C.rglob('*.tmp'):
        tmp.unlink()
    T, R, ex = exploded_routes()
    build_fields(T, ex)
    write_offmax()
    run_pool(run_train, sorted(t for t in [(F, d, s) for F in FIELDS for d in days(TRAIN) for s in SEEDS] if not ok(train_path(t))), 'entrenamiento')
    for F in FIELDS:
        select(F, R, ex, T)
    del ex
    sel = pd.read_parquet(A / 'seleccion.parquet')
    scen = ['base'] + sorted({f'{e}__{k}' for e, k in zip(sel.estrategia, sel.presupuesto_km)}) + [f'simulador_campo__{k}' for k in BUDGETS]
    tasks = [(F, s, d, sd) for F in FIELDS for s in scen for d in days(TEST) for sd in SEEDS]
    run_pool(run_eval, sorted(t for t in tasks if not ok(eval_path(t))), 'evaluacion')
    print('LISTO', flush=True)
