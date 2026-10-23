# -*- coding: utf-8 -*-
"""CEUS revision driver (protocolo_revision.md). Usage: python rev_run.py E1|E3|E2|E4
  E1  P0.2 segment-scale static rules + P1 hybrid rules (M0, principal metric, all budgets)
  E3  P0.1-C hot-day behaviour B1/B2 (M0, principal, 400 km)
  E2  P0.3 exposure metrics niosh15/niosh0/u24/u26 (M0, 400 km; simulator rule re-trained per metric)
  E4  P0.1-A/B alternative mobility Mroute/Mdest (principal, 400 km; flow and simulator re-derived; flujoM0 = principal streets)
Rules already evaluated in mitigacion/arbolado (same model, days, seeds) are not re-run in E1."""
import sys, glob
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from rev_common import *

KM400 = [400]
CORE = ['estatico', 'vulnerabilidad', 'sin_arboles', 'aleatorio_1', 'SR_pop_250', 'SR_heat_250']
LAMBDAS = [1, 3, 10]


def static_rules():
    fp = REV / 'sel' / 'static.parquet'
    if ok(fp):
        return pd.read_parquet(fp)
    old = pd.read_parquet(ARB / 'seleccion.parquet').rename(columns={'estrategia': 'rule', 'presupuesto_km': 'km'})
    old = old[old.rule.isin(['aleatorio_1', 'aleatorio_2', 'aleatorio_3', 'estatico', 'vulnerabilidad', 'sin_arboles'])]
    S = pd.read_parquet(ARB / 'tramos_calle.parquet')
    cand = S[S.gap > 0].copy()
    m = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet',
                        columns=['x_rep', 'y_rep', 'n_edad_60_mas', 'indice_vulnerabilidad'])
    m = m[m.n_edad_60_mas > 0].reset_index(drop=True)
    m['vpct'] = m.indice_vulnerabilidad.rank(pct=True)
    tree = cKDTree(np.c_[m.x_rep, m.y_rep]); xy = np.c_[cand.x, cand.y]
    import rasterio
    with rasterio.open(ROOT / 'data/raw/lst_gran_santiago.tif') as src:
        lst = np.array([v[0] for v in src.sample(zip(cand.x, cand.y))], float)
    lst[~np.isfinite(lst) | (lst < -50)] = np.nan
    cand['hpct'] = pd.Series(lst, index=cand.index).fillna(np.nanmedian(lst)).rank(pct=True).values
    rows = []
    for r in [100, 250]:
        nb = tree.query_ball_point(xy, r=r)
        pop = np.array([m.n_edad_60_mas.values[i].sum() for i in nb], float)
        vw = np.array([np.average(m.vpct.values[i], weights=m.n_edad_60_mas.values[i]) if len(i) else 0.0 for i in nb])
        for name, score in [(f'SR_pop_{r}', pop * cand.gap.values), (f'SR_vuln_{r}', pop * vw * cand.gap.values),
                            (f'SR_heat_{r}', pop * vw * cand.hpct.values * cand.gap.values)]:
            o = cand.assign(score=score).sort_values('score', ascending=False)
            rows += [(name, km, c) for km in BUDGETS for c in take(o, km)]
    sel = pd.concat([old[['rule', 'km', 'calle']], pd.DataFrame(rows, columns=['rule', 'km', 'calle'])], ignore_index=True)
    save(sel, fp)
    return sel


def mobility_rules(mob, ex, w):
    """flujo and hybrid rules for a mobility model (no heat)."""
    S = pd.read_parquet(ARB / 'tramos_calle.parquet'); cand = S[S.gap > 0]
    pw = w.assign(high=(w.vuln_group == 'alta').astype(float)).groupby(['origin_node', 'dest_node']).agg(n=('agent_id', 'size'), h=('high', 'sum')).reset_index()
    e = ex[['origin_node', 'dest_node', 'calle']].drop_duplicates().merge(pw, on=['origin_node', 'dest_node'])
    rows = []
    for lam in [0] + LAMBDAS:
        f = (e.n + lam * e.h).groupby(e.calle).sum()
        o = cand.assign(score=cand.calle.map(f).fillna(0) * cand.gap).sort_values('score', ascending=False)
        rows += [('flujo' if lam == 0 else f'hyb_l{lam}', km, c) for km in BUDGETS for c in take(o, km)]
    return pd.DataFrame(rows, columns=['rule', 'km', 'calle'])


def simulator_rule(mob, metric, ex, w):
    files = glob.glob(str(REV / 'train' / f'{mob}__{metric}' / '*.parquet'))
    if mob == 'M0' and metric == 'principal':
        files = glob.glob(str(ARB / 'entrenamiento' / '*.parquet'))          # identical runs already done
    assert len(files) == 18, f'entrenamiento incompleto {mob} {metric}: {len(files)}'
    H = pd.concat([pd.read_parquet(f) for f in files]).groupby('agent_id').heat_load.mean()
    ph = w.assign(heat=w.agent_id.map(H).fillna(0)).groupby(['origin_node', 'dest_node']).heat.sum().reset_index()
    e = ex.merge(ph, on=['origin_node', 'dest_node']); e = e[e.heat > 0]
    expo = (e.heat * e.len / e.route_length_m).groupby(e.calle).sum()
    S = pd.read_parquet(ARB / 'tramos_calle.parquet'); cand = S[S.gap > 0]
    o = cand.assign(score=cand.calle.map(expo).fillna(0) / cand.length * cand.gap).sort_values('score', ascending=False)
    return pd.DataFrame([(f'simulador_{metric}', km, c) for km in BUDGETS for c in take(o, km)], columns=['rule', 'km', 'calle'])


def prepare(mob, metrics):
    """Selections + deltas for a mobility model and the listed metrics."""
    T, R, ex = exploded(mob)
    w = pd.read_parquet(MOBS[mob][0], columns=['agent_id', 'origin_node', 'dest_node', 'vuln_group'])
    parts = [static_rules(), mobility_rules(mob, ex, w)]
    if mob != 'M0':
        m0 = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet')
        parts.append(m0[m0.rule == 'flujo'].assign(rule='flujoM0'))
    for metric in metrics:
        parts.append(simulator_rule(mob, metric, ex, w))
    sel = pd.concat(parts, ignore_index=True)
    save(sel, REV / 'sel' / f'{mob}__{metrics[0]}.parquet')
    build_deltas(mob, sel, R, ex)
    return sel


def train_tasks(mob, metric):
    return [(mob, metric, d, s) for d in days(TRAIN) for s in SEEDS if not ok(train_path(mob, metric, d, s), 'heat_load')]


def eval_tasks(mob, metric, behav, scens):
    return [(mob, metric, behav, sc, d, s) for sc in scens for d in days(TEST) for s in SEEDS
            if not ok(eval_path(mob, metric, behav, sc, d, s), 'heat_load')]


if __name__ == '__main__':
    stage = sys.argv[1]
    for tmp in REV.rglob('*.tmp'):
        if 'mob_' not in str(tmp):
            tmp.unlink()
    if stage == 'E1':
        prepare('M0', ['principal'])
        sc = ['base'] + [f'SR_{k}_{r}__{km}' for k in ['pop', 'vuln', 'heat'] for r in [100, 250] for km in BUDGETS] + \
             [f'hyb_l{l}__{km}' for l in LAMBDAS for km in BUDGETS]
        run_pool(run_eval, sorted(eval_tasks('M0', 'principal', 'none', sc)), 'E1')
    elif stage == 'E3':
        prepare('M0', ['principal'])
        sc = ['base', 'simulador_principal__400', 'flujo__400'] + [f'{r}__400' for r in CORE]
        run_pool(run_eval, sorted(eval_tasks('M0', 'principal', 'B1', sc) + eval_tasks('M0', 'principal', 'B2', sc)), 'E3')
    elif stage == 'E2':
        mets = ['niosh15', 'niosh0', 'u24', 'u26']
        run_pool(run_train, sorted(t for m in mets for t in train_tasks('M0', m)), 'E2 entrenamiento')
        prepare('M0', ['principal'])
        T, R, ex = exploded('M0'); w = pd.read_parquet(MOBS['M0'][0], columns=['agent_id', 'origin_node', 'dest_node', 'vuln_group'])
        sims = pd.concat([simulator_rule('M0', m, ex, w) for m in mets]); build_deltas('M0', sims, R, ex)
        todo = []
        for m in mets:
            sc = ['base', f'simulador_{m}__400', 'flujo__400'] + [f'{r}__400' for r in CORE]
            todo += eval_tasks('M0', m, 'none', sc)
        run_pool(run_eval, sorted(todo), 'E2')
    elif stage == 'E4':
        for mob in ['Mroute', 'Mdest']:
            if not MOBS[mob][0].exists():
                print(f'{mob}: capa de movilidad aún no lista', flush=True); continue
            run_pool(run_train, sorted(train_tasks(mob, 'principal')), f'E4 entrenamiento {mob}')
            prepare(mob, ['principal'])
            sc = ['base', 'simulador_principal__400', 'flujo__400', 'flujoM0__400'] + [f'{r}__400' for r in CORE]
            run_pool(run_eval, sorted(eval_tasks(mob, 'principal', 'none', sc)), f'E4 {mob}')
    print(f'LISTO {stage}', flush=True)
