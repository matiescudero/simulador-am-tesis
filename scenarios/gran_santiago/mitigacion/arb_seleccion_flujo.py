# -*- coding: utf-8 -*-
"""Tree-planting scenario, extra strategy 'flujo': streets ranked by older-adult walking FLOW (number of simulated
walkers whose route uses the segment) × canopy gap — i.e. knowing where people walk but NOT where/when it is hot
(the analogue of pedestrian counts). Same budgets and canopy target as the other strategies. Appends to seleccion.parquet."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
A = D / 'arbolado'
BUDGETS = [100, 200, 400]
SEL = pd.read_parquet(A / 'seleccion.parquet')
if 'flujo' in set(SEL.estrategia):
    print('flujo ya estaba en la selección'); raise SystemExit
S = pd.read_parquet(A / 'tramos_calle.parquet')
cand = S[S.gap > 0].copy()
T = pd.read_parquet(D / 'rutas' / 'tramos.parquet')
w = pd.read_parquet(ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet', columns=['origin_node', 'dest_node'])
npair = w.groupby(['origin_node', 'dest_node']).size().rename('n').reset_index()
R = pd.concat([pd.read_parquet(f, columns=['origin_node', 'dest_node', 'edges']) for f in glob.glob(str(D / 'rutas' / 'bloque_*.parquet'))])
R = R.merge(npair, on=['origin_node', 'dest_node'])
ex = R[['n', 'edges']].explode('edges')
ex['calle'] = T.calle.values[ex.edges.astype(int).values]
flow = ex.groupby('calle').n.sum()
cand['flujo'] = cand.calle.map(flow).fillna(0)
rows = []
for km in BUDGETS:
    o = cand.assign(score=cand.flujo * cand.gap).sort_values('score', ascending=False)
    c = o.length.cumsum() / 1000
    rows += [('flujo', km, x) for x in o.calle[c <= km]]
NEW = pd.DataFrame(rows, columns=['estrategia', 'presupuesto_km', 'calle'])
out = pd.concat([SEL, NEW], ignore_index=True)
tmp = A / 'seleccion.tmp'; out.to_parquet(tmp); tmp.replace(A / 'seleccion.parquet')
sim = SEL[SEL.estrategia == 'simulador']
for km in BUDGETS:
    a, b = set(NEW[NEW.presupuesto_km == km].calle), set(sim[sim.presupuesto_km == km].calle)
    print(f'{km} km: flujo {len(a)} tramos | coincidencia con la estrategia del simulador: {100 * len(a & b) / len(a):.0f}%')
