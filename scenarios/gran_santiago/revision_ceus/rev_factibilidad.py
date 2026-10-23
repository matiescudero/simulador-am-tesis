# -*- coding: utf-8 -*-
"""Feasibility sensitivity (fixed 22-oct-2026 before running). Not every street can take new shade (sidewalk width, wires,
utilities, permits). Some streets are declared infeasible for ALL rules and each rule takes the next streets of its own
ranking (M0, principal metric, 400 km, test days, 3 seeds). Exclusions:
  r25 / r50  random 25% / 50% of candidate streets (seed 2110)
  noav       streets whose main OSM class (by length) is a main road: trunk, primary, secondary, tertiary (+ links)
  tech       streets mainly on bridges, tunnels, steps or busways
Rules: walking flow and the best street-level residential rule (SR_pop_250). Claim tested: the flow rule still averts
several times more than the best residential rule. Usage: python rev_factibilidad.py  (resumable; then prints the table)."""
import glob
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from rev_common import *

KM = 400
MAIN = {'trunk', 'primary', 'secondary', 'tertiary', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'}


def street_class():
    """Main OSM class of each street key (longest share), and whether it lies mainly on bridges/tunnels/steps/busways."""
    fp = REV / 'calle_clase_osm.parquet'
    if ok(fp):
        return pd.read_parquet(fp)
    from lxml import etree
    ns = '{http://graphml.graphdrawing.org/xmlns}'
    keys = {'d13': 'highway', 'd18': 'bridge', 'd24': 'tunnel'}
    rows = []
    for _, el in etree.iterparse(str(ROOT / 'data/raw/red_peatonal_gran_santiago.graphml'), tag=ns + 'edge'):
        r = {'u': int(el.get('source')), 'v': int(el.get('target'))}
        for d in el.findall(ns + 'data'):
            k = keys.get(d.get('key'))
            if k:
                r[k] = d.text
        rows.append(r); el.clear()
    E = pd.DataFrame(rows).drop_duplicates(['u', 'v'])
    T = pd.read_parquet(MIT / 'rutas' / 'tramos.parquet', columns=['u', 'v', 'length', 'calle']).merge(E, on=['u', 'v'], how='left')
    T['hw'] = T.highway.fillna('?').str.replace(r"[\[\]' ]", '', regex=True).str.split(',').str[0]
    T['tech'] = T.bridge.notna() | T.tunnel.notna() | T.hw.isin(['steps', 'busway'])
    main = T.groupby(['calle', 'hw']).length.sum().reset_index().sort_values('length').drop_duplicates('calle', keep='last').set_index('calle').hw
    tech = T.assign(lt=T.length * T.tech).groupby('calle').lt.sum() / T.groupby('calle').length.sum() > 0.5
    out = pd.DataFrame({'hw': main, 'tech': tech}).reset_index()
    save(out, fp)
    return out


def exclusions(cand):
    cls = street_class().set_index('calle').reindex(cand.calle)
    rng = np.random.default_rng(2110)
    u = rng.random(len(cand))
    return {'r25': set(cand.calle[u < 0.25]), 'r50': set(cand.calle[u < 0.50]),
            'noav': set(cand.calle[cls.hw.isin(MAIN).values]), 'tech': set(cand.calle[cls.tech.fillna(False).values])}


def selections(R, ex):
    S = pd.read_parquet(ARB / 'tramos_calle.parquet'); cand = S[S.gap > 0].reset_index(drop=True)
    w = pd.read_parquet(MOBS['M0'][0], columns=['agent_id', 'origin_node', 'dest_node'])
    pw = w.groupby(['origin_node', 'dest_node']).size().rename('n').reset_index()
    e = ex[['origin_node', 'dest_node', 'calle']].drop_duplicates().merge(pw, on=['origin_node', 'dest_node'])
    flow = cand.calle.map(e.n.groupby(e.calle).sum()).fillna(0).values * cand.gap.values
    m = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['x_rep', 'y_rep', 'n_edad_60_mas'])
    m = m[m.n_edad_60_mas > 0].reset_index(drop=True)
    nb = cKDTree(np.c_[m.x_rep, m.y_rep]).query_ball_point(np.c_[cand.x, cand.y], r=250)
    pop = np.array([m.n_edad_60_mas.values[i].sum() for i in nb], float) * cand.gap.values
    # check: without exclusions the re-implemented rankings reproduce the evaluated selections
    ref = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet'); ref = ref[ref.km == KM]
    for name, sc in [('flujo', flow), ('SR_pop_250', pop)]:
        mine = set(take(cand.assign(score=sc).sort_values('score', ascending=False), KM))
        print(f'control {name}: idéntica a la selección evaluada = {mine == set(ref[ref.rule == name].calle)}', flush=True)
    rows = []
    for xn, xs in exclusions(cand).items():
        keep = ~cand.calle.isin(xs)
        print(f'{xn}: excluye {100 * (~keep).mean():.0f}% de las calles candidatas ({cand.length[~keep].sum() / 1000:.0f} km)', flush=True)
        for name, sc in [('flujo', flow), ('SR_pop_250', pop)]:
            o = cand[keep].assign(score=sc[keep.values]).sort_values('score', ascending=False)
            rows += [(f'fx_{xn}_{name}', KM, c) for c in take(o, KM)]
    return pd.DataFrame(rows, columns=['rule', 'km', 'calle'])


def table():
    scen = ['base'] + [f'fx_{x}_{r}__{KM}' for x in ['r25', 'r50', 'noav', 'tech'] for r in ['flujo', 'SR_pop_250']]
    fs = [f for f in glob.glob(str(REV / 'eval' / 'M0__principal__none' / '*.parquet')) if Path(f).stem.rsplit('__', 2)[0] in scen]
    D = pd.concat([pd.read_parquet(f).assign(scen=Path(f).stem.rsplit('__', 2)[0], k=Path(f).stem) for f in fs])
    city = D.groupby(['scen', 'k']).heat_load.sum().groupby('scen').mean()
    T = pd.read_csv(REV / 'rev_resultados.csv')
    P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none') & (T.km == KM)].drop_duplicates('rule', keep='last').set_index('rule')
    out = [dict(exclusion='none (principal)', flujo=P.burden_averted_pct['flujo'], SR_pop_250=P.burden_averted_pct['SR_pop_250'])]
    for x in ['r25', 'r50', 'noav', 'tech']:
        out.append(dict(exclusion=x, **{r: 100 * (1 - city[f'fx_{x}_{r}__{KM}'] / city['base']) for r in ['flujo', 'SR_pop_250']}))
    O = pd.DataFrame(out); O['ratio'] = O.flujo / O.SR_pop_250
    O.to_csv(REV / 'factibilidad_resultados.csv', index=False)
    print(O.round(2).to_string(index=False))


if __name__ == '__main__':
    if not (REV / 'sel' / 'factibilidad.parquet').exists():
        T, R, ex = exploded('M0')
        sel = selections(R, ex)
        build_deltas('M0', sel, R, ex)
        save(sel, REV / 'sel' / 'factibilidad.parquet')
    sel = pd.read_parquet(REV / 'sel' / 'factibilidad.parquet')
    todo = [('M0', 'principal', 'none', f'{r}__{KM}', d, s) for r in sel.rule.unique() for d in days(TEST) for s in SEEDS
            if not ok(eval_path('M0', 'principal', 'none', f'{r}__{KM}', d, s), 'heat_load')]
    run_pool(run_eval, sorted(todo), 'factibilidad')
    table()
