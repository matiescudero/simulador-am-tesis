# -*- coding: utf-8 -*-
"""Tree-planting scenario, step 2: street selection for each strategy and budget (decided before seeing results).
Unit = undirected street segment. Planting = canopy raised to 50% on segments currently below 50%. Budget = km of
segments planted (100, 200, 400). Strategies:
  aleatorio_1..3   random segments (3 draws)
  estatico         census zones ranked by the classic static index (z(1−NDVI) + z(% 60+) + z(vulnerability)); within the
                   zone ranking, segments with the largest canopy gap first
  vulnerabilidad   zones ranked by % of older adults in high-vulnerability blocks; then largest canopy gap
  sin_arboles      citywide, segments with the largest canopy gap (lowest canopy)
  simulador        segments ranked by simulated older-adult heat exposure per metre × canopy gap, from the TRAINING days
Outputs: arbolado/seleccion.parquet (estrategia, presupuesto_km, calle) and arbolado/tramos_calle.parquet."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
TARGET, BUDGETS = 0.5, [100, 200, 400]
rng = np.random.default_rng(2026)

# ── street segments (undirected), with census zone / comuna ──
T = pd.read_parquet(D / 'rutas' / 'tramos.parquet')
S = T.groupby('calle').agg(length=('length', 'min'), canopy=('canopy_frac', 'mean'), x=('x', 'first'), y=('y', 'first')).reset_index()
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet')[
    ['MANZENT', 'n_per', 'n_edad_60_mas', 'indice_vulnerabilidad', 'vuln_group', 'ndvi_norm', 'geometry']].to_crs(32719)
pts = gpd.GeoDataFrame(S, geometry=gpd.points_from_xy(S.x, S.y), crs=32719)
j = gpd.sjoin_nearest(pts, manz[['MANZENT', 'geometry']], how='inner', max_distance=100)
j = j[~j.index.duplicated()]
S = pd.DataFrame(j.drop(columns=['geometry', 'index_right']))
S['ZONA'] = (S.MANZENT.astype('int64') // 1000); S['CUT'] = (S.MANZENT.astype('int64') // 10**9).astype(int)
S['gap'] = np.clip(TARGET - S.canopy, 0, None)
cand = S[S.gap > 0].copy()
tot_km = S.length.sum() / 1000
print(f'tramos en el área: {len(S):,} ({tot_km:,.0f} km); con copa < 50%: {len(cand):,} ({cand.length.sum() / 1000:,.0f} km)')

# ── zone indices ──
z = lambda s: (s - s.mean()) / s.std()
m = manz[manz.n_per > 0].copy()
m['E1'] = z(1 - m.ndvi_norm) + z(m.n_edad_60_mas / m.n_per) + z(m.indice_vulnerabilidad)
m['ZONA'] = (m.MANZENT.astype('int64') // 1000)
zon = m.groupby('ZONA').apply(lambda g: pd.Series({'E1': np.average(g.E1, weights=g.n_edad_60_mas + 1e-9),
                                                   'pvuln': np.average(g.vuln_group == 'alta', weights=g.n_edad_60_mas + 1e-9)}))
cand = cand.merge(zon, left_on='ZONA', right_index=True, how='left')

# ── simulated exposure per street (training days) ──
H = pd.concat([pd.read_parquet(f) for f in glob.glob(str(D / 'arbolado' / 'entrenamiento' / '*.parquet'))]).groupby('agent_id').heat_load.mean()
w = pd.read_parquet(ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet', columns=['agent_id', 'origin_node', 'dest_node'])
w['heat'] = w.agent_id.map(H).fillna(0)
pair_heat = w.groupby(['origin_node', 'dest_node']).heat.sum().reset_index()
R = pd.concat([pd.read_parquet(f) for f in glob.glob(str(D / 'rutas' / 'bloque_*.parquet'))])
R = R.merge(pair_heat, on=['origin_node', 'dest_node'], how='inner')
R = R[R.heat > 0]
ex = R[['heat', 'route_length_m', 'edges']].explode('edges')
ex['edges'] = ex.edges.astype(int)
ex['len'] = T.length.values[ex.edges.values]
ex['calle'] = T.calle.values[ex.edges.values]
ex['expo'] = ex.heat * ex.len / ex.route_length_m          # heat accrued on this segment (distributed by length)
expo = ex.groupby('calle').expo.sum()
cand['expo_m'] = cand.calle.map(expo).fillna(0) / cand.length
print(f'tramos con exposición simulada > 0: {(cand.expo_m > 0).sum():,}')


def take(order_df, km):
    c = order_df.length.cumsum() / 1000
    return order_df.calle[c <= km].tolist()


rows = []
for km in BUDGETS:
    for r in range(3):
        rows += [('aleatorio_%d' % (r + 1), km, c) for c in take(cand.sample(frac=1, random_state=100 + r), km)]
    rows += [('estatico', km, c) for c in take(cand.sort_values(['E1', 'gap'], ascending=[False, False]), km)]
    rows += [('vulnerabilidad', km, c) for c in take(cand.sort_values(['pvuln', 'gap'], ascending=[False, False]), km)]
    rows += [('sin_arboles', km, c) for c in take(cand.sample(frac=1, random_state=7).sort_values('gap', ascending=False, kind='stable'), km)]
    rows += [('simulador', km, c) for c in take(cand.assign(score=cand.expo_m * cand.gap).sort_values('score', ascending=False), km)]
SEL = pd.DataFrame(rows, columns=['estrategia', 'presupuesto_km', 'calle'])
SEL.to_parquet(D / 'arbolado' / 'seleccion.parquet')
S.to_parquet(D / 'arbolado' / 'tramos_calle.parquet')
summ = SEL.merge(S[['calle', 'length', 'canopy', 'CUT']], on='calle').groupby(['estrategia', 'presupuesto_km']).agg(
    km=('length', lambda x: x.sum() / 1000), tramos=('calle', 'size'), copa_previa=('canopy', 'mean'), comunas=('CUT', 'nunique'))
summ['% de la red'] = 100 * summ.km / tot_km
print(summ.round(2).to_string())
