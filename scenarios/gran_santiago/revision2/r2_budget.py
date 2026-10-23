# -*- coding: utf-8 -*-
"""Revision round 2, R2.1 — equal-resource canopy budget (protocolo_revision2.md). Every rule keeps its ranking; segments
are taken in rank order while the cumulative canopy-deficit cost C_e = L_e * max(0, 0.5 - s_e) stays within the budget
(0.75 / 1.5 / 3.0 % of the total eligible deficit). Budget codes in file names: 75, 150, 300 (= 0.75, 1.5, 3.0 %).
Reuses revision_ceus machinery (rankings, deltas, simulation). Resumable."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'revision_ceus'))
import numpy as np, pandas as pd
import rev_run, rev_common
from rev_common import ROOT, ARB, REV, save, ok, exploded, build_deltas, run_pool, run_eval, eval_path, days, TEST, SEEDS

OUT = Path(__file__).resolve().parent
S = pd.read_parquet(ARB / 'tramos_calle.parquet')
CAND = S[S.gap > 0].copy()
TOTAL = float((CAND.length * CAND.gap).sum() / 1000)
FRACS = {75: 0.0075, 150: 0.015, 300: 0.030}


def take_cost(order, code):
    c = (order.length * order.gap).cumsum() / 1000
    return order.calle[c <= FRACS[code] * TOTAL].tolist()


def zone_orders():
    """Same orderings as mitigacion/arb_seleccion.py for the zone-based, random and lowest-canopy rules."""
    import geopandas as gpd
    manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet')[
        ['MANZENT', 'n_per', 'n_edad_60_mas', 'indice_vulnerabilidad', 'vuln_group', 'ndvi_norm']]
    z = lambda s: (s - s.mean()) / s.std()
    m = manz[manz.n_per > 0].copy()
    m['E1'] = z(1 - m.ndvi_norm) + z(m.n_edad_60_mas / m.n_per) + z(m.indice_vulnerabilidad)
    m['ZONA'] = m.MANZENT.astype('int64') // 1000
    zon = m.groupby('ZONA').apply(lambda g: pd.Series({'E1': np.average(g.E1, weights=g.n_edad_60_mas + 1e-9),
                                                       'pvuln': np.average(g.vuln_group == 'alta', weights=g.n_edad_60_mas + 1e-9)}))
    cand = S[S.gap > 0].copy().merge(zon, left_on='ZONA', right_index=True, how='left')
    o = {f'aleatorio_{r + 1}': cand.sample(frac=1, random_state=100 + r) for r in range(3)}
    o['estatico'] = cand.sort_values(['E1', 'gap'], ascending=[False, False])
    o['vulnerabilidad'] = cand.sort_values(['pvuln', 'gap'], ascending=[False, False])
    o['sin_arboles'] = cand.sample(frac=1, random_state=7).sort_values('gap', ascending=False, kind='stable')
    return o


if __name__ == '__main__':
    print(f'déficit total elegible: {TOTAL:.1f} km-copa; presupuestos: ' + ', '.join(f'{k}={v * TOTAL:.1f}' for k, v in FRACS.items()), flush=True)
    fp = REV / 'sel' / 'M0__resource.parquet'
    if not ok(fp):
        # check: with the length budget, the re-implemented zone orders reproduce the original selections
        orig = pd.read_parquet(ARB / 'seleccion.parquet')
        zo = zone_orders()
        for r, o in zo.items():
            a = set(rev_common.take(o, 400)); b = set(orig[(orig.estrategia == r) & (orig.presupuesto_km == 400)].calle)
            assert a == b, f'orden de {r} no reproduce la selección original'
        rows = [(r, k, c) for r, o in zo.items() for k in FRACS for c in take_cost(o, k)]
        # mobility / residential / simulator rules: same ranking code as round 1, cost budget instead of length
        rev_run.take = take_cost; rev_run.BUDGETS = list(FRACS)
        T, R, ex = exploded('M0')
        w = pd.read_parquet(rev_common.MOBS['M0'][0], columns=['agent_id', 'origin_node', 'dest_node', 'vuln_group'])
        rev_run.ok = lambda *a, **k: False                     # force static_rules() to recompute instead of reading the cache
        rev_run.save = lambda *a, **k: None
        parts = [pd.DataFrame(rows, columns=['rule', 'km', 'calle']),
                 rev_run.static_rules().query("rule.str.startswith('SR_')", engine='python'),
                 rev_run.mobility_rules('M0', ex, w), rev_run.simulator_rule('M0', 'principal', ex, w)]
        sel = pd.concat(parts, ignore_index=True)
        save(sel, fp)
        build_deltas('M0', sel, R, ex)
    sel = pd.read_parquet(fp)
    cost = sel.merge(S[['calle', 'length', 'gap']], on='calle').assign(C=lambda d: d.length * d.gap / 1000, L=lambda d: d.length / 1000)
    summ = cost.groupby(['rule', 'km']).agg(street_km=('L', 'sum'), canopy_deficit_km=('C', 'sum')).reset_index()
    summ.to_csv(OUT / 'canopy_budget_selections.csv', index=False)
    print(summ[summ.km == 300].round(1).to_string(index=False), flush=True)
    sc = [f'{r}__{k}' for r, k in sel[['rule', 'km']].drop_duplicates().itertuples(index=False)]
    todo = [('M0', 'principal', 'none', x, d, s_) for x in ['base'] + sc for d in days(TEST) for s_ in SEEDS
            if not ok(eval_path('M0', 'principal', 'none', x, d, s_), 'heat_load')]
    run_pool(run_eval, sorted(todo), 'R2.1')
    print('LISTO R2.1', flush=True)
