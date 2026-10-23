# -*- coding: utf-8 -*-
"""Re-route the unique (origin, destination) pairs of the invariant layer v7 and KEEP the street segments of each
route (the original build only kept aggregates). Same graph, canopy and igraph construction as build.py, so the
routes are identical (checked against route_pairs.parquet). Run in the conda 'ox' env.

Outputs (scenarios/gran_santiago/mitigacion/rutas/):
  tramos.parquet           igraph edge id → OSM u, v, length, canopy_frac, midpoint x/y, undirected street key
  bloque_XXXX.parquet      per OD pair: origin_node, dest_node, route_length_m, shade_route, edges (list of edge ids)
Crash-safe: one file per block of origins, written atomically; re-running skips finished blocks."""
import os, sys, importlib.util, time
from pathlib import Path
for _pkg, _rel in (('rasterio', 'proj_data'), ('pyproj', 'proj_dir/share/proj')):
    _spec = importlib.util.find_spec(_pkg)
    if _spec is not None and (Path(_spec.origin).parent / _rel / 'proj.db').exists():
        os.environ['PROJ_LIB'] = os.environ['PROJ_DATA'] = str(Path(_spec.origin).parent / _rel); break
import numpy as np, pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.invariant.network import load_projected_graph, build_igraph
from src.simulador.invariant.canopy import add_edge_canopy
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion' / 'rutas'
OUT.mkdir(parents=True, exist_ok=True)
for tmp in OUT.glob('*.tmp'):
    tmp.unlink()
N_BLOCKS = 200

t0 = time.perf_counter()
G = load_projected_graph(ROOT / 'data' / 'raw' / 'red_peatonal_gran_santiago.graphml', 'EPSG:32719')
add_edge_canopy(G, ROOT / 'data' / 'processed' / 'canopy' / 'canopy_frac_3m_gran_santiago.tif')
igx = build_igraph(G)
print(f'grafo listo: {igx.ig_G.vcount():,} nodos, {igx.ig_G.ecount():,} aristas [{time.perf_counter() - t0:.0f}s]', flush=True)

fp_t = OUT / 'tramos.parquet'
if not fp_t.exists():
    es = igx.ig_G.es
    src = np.array([e.source for e in es]); tgt = np.array([e.target for e in es])
    nx_ = np.array([G.nodes[n]['x'] for n in igx.nodes_list]); ny_ = np.array([G.nodes[n]['y'] for n in igx.nodes_list])
    T = pd.DataFrame({'edge': np.arange(len(es)), 'u': [igx.nodes_list[i] for i in src], 'v': [igx.nodes_list[i] for i in tgt],
                      'length': es['length'], 'canopy_frac': es['canopy_frac'],
                      'x': (nx_[src] + nx_[tgt]) / 2, 'y': (ny_[src] + ny_[tgt]) / 2})
    T['calle'] = np.minimum(src, tgt).astype(np.int64) * 10_000_000 + np.maximum(src, tgt)   # undirected segment key
    T.to_parquet(fp_t)

w = pd.read_parquet(ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet', columns=['origin_node', 'dest_node'])
pairs = w.dropna().drop_duplicates()
origins = np.array(sorted(pairs.origin_node.unique()))
blocks = np.array_split(origins, N_BLOCKS)
ref = pd.read_parquet(ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'route_pairs.parquet')
for b, orig in enumerate(blocks):
    fp = OUT / f'bloque_{b:04d}.parquet'
    if fp.exists():
        continue
    rows = []
    for origin, grp in pairs[pairs.origin_node.isin(orig)].groupby('origin_node'):
        srcn = igx.node_to_idx[origin]
        dests = grp.dest_node.tolist()
        epaths = igx.ig_G.get_shortest_paths(srcn, [igx.node_to_idx[d] for d in dests], weights='length', output='epath')
        for d, ep in zip(dests, epaths):
            if not ep:
                continue
            lens = np.asarray(igx.ig_G.es[ep]['length'], float); can = np.asarray(igx.ig_G.es[ep]['canopy_frac'], float)
            L = float(lens.sum())
            rows.append((origin, d, L, float((lens * can).sum() / L) if L > 0 else 0.0, np.asarray(ep, dtype=np.int32)))
    df = pd.DataFrame(rows, columns=['origin_node', 'dest_node', 'route_length_m', 'shade_route', 'edges'])
    tmp = fp.with_suffix('.tmp'); df.to_parquet(tmp); os.replace(tmp, fp)
    if b % 10 == 0:
        chk = df.merge(ref, on=['origin_node', 'dest_node'], suffixes=('', '_ref'))
        dl = np.abs(chk.route_length_m - chk.route_length_m_ref).max() if len(chk) else np.nan
        print(f'bloque {b + 1}/{N_BLOCKS}: {len(df):,} pares | dif. máx. de largo vs capa v7: {dl:.3f} m [{time.perf_counter() - t0:.0f}s]', flush=True)
print('LISTO', flush=True)
