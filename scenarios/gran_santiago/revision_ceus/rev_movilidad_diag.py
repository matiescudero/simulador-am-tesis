# -*- coding: utf-8 -*-
"""P0.1 diagnostics for each alternative mobility model vs the principal one (M0): walkers, route length, share of
walkers whose destination/route changed, Spearman correlation of segment-level walking flow, and Jaccard overlap of the
flow-rule selections at 100/200/400 km. Writes rev_movilidad_diag.csv."""
import pandas as pd, numpy as np
from rev_common import REV, MOBS, exploded

flows, info = {}, []
for mob in MOBS:
    if not MOBS[mob][0].exists():
        continue
    T, R, ex = exploded(mob)
    w = pd.read_parquet(MOBS[mob][0], columns=['agent_id', 'origin_node', 'dest_node', 'route_length_m'])
    n = w.groupby(['origin_node', 'dest_node']).size().rename('n').reset_index()
    e = ex[['origin_node', 'dest_node', 'calle']].drop_duplicates().merge(n, on=['origin_node', 'dest_node'])
    flows[mob] = e.groupby('calle').n.sum()
    info.append(dict(mob=mob, walkers=len(w), route_median_m=w.route_length_m.median(), route_mean_m=w.route_length_m.mean(), w=w))
m0 = info[0]['w'].set_index('agent_id')
rows = []
for d in info:
    mob = d['mob']; w = d['w'].set_index('agent_id')
    j = m0.join(w, rsuffix='_m', how='inner')
    f = pd.concat([flows['M0'], flows[mob]], axis=1, keys=['a', 'b']).fillna(0)
    rec = dict(mob=mob, walkers=d['walkers'], route_median_m=round(d['route_median_m']), route_mean_m=round(d['route_mean_m']),
               dest_changed_pct=100 * (j.dest_node != j.dest_node_m).mean(), spearman_flow=f.a.rank().corr(f.b.rank()),
               pearson_flow=f.a.corr(f.b))
    sel_m = REV / 'sel' / f'{mob}__principal.parquet'
    if sel_m.exists():
        s0 = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet'); s1 = pd.read_parquet(sel_m)
        for km in [100, 200, 400]:
            a = set(s0[(s0.rule == 'flujo') & (s0.km == km)].calle); b = set(s1[(s1.rule == 'flujo') & (s1.km == km)].calle)
            rec[f'jaccard_flow_{km}'] = len(a & b) / len(a | b)
    rows.append(rec)
D = pd.DataFrame(rows)
D.to_csv(REV / 'rev_movilidad_diag.csv', index=False)
pd.set_option('display.width', 200)
print(D.round(3).to_string(index=False))
