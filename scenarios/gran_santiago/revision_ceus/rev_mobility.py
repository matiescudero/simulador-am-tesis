# -*- coding: utf-8 -*-
"""CEUS revision, P0.1 (A, B) — alternative mobility layers (protocolo_revision.md). Run in the conda 'ox' env.
  Mroute : same walkers and destinations; routes = shortest paths with edge costs length × exp(N(0, 0.3)) (one draw,
           seed 2026) — a detour-tolerant, non-shortest route choice.
  Mdest  : same walkers, purposes and target-distance tables; destination drawn at random among the 5 purpose-compatible
           facilities whose straight-line distance is closest to a freshly sampled target (instead of the single closest).
For each layer writes: walkers.parquet (same agent_id; new dest/route/shade/elev/uhi_x) and rutas/bloque_*.parquet
(origin_node, dest_node, route_length_m, shade_route, edges). Crash-safe: blocks written atomically, resumable."""
import os, sys, importlib.util, time
from pathlib import Path
for _pkg, _rel in (('rasterio', 'proj_data'), ('pyproj', 'proj_dir/share/proj')):
    _spec = importlib.util.find_spec(_pkg)
    if _spec is not None and (Path(_spec.origin).parent / _rel / 'proj.db').exists():
        os.environ['PROJ_LIB'] = os.environ['PROJ_DATA'] = str(Path(_spec.origin).parent / _rel); break
import numpy as np, pandas as pd, geopandas as gpd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
import config as cfg
from scipy.spatial import cKDTree
from src.simulador.invariant.network import load_projected_graph, build_igraph
from src.simulador.invariant.canopy import add_edge_canopy
from src.simulador.invariant.walkers import build_destinations, sample_target_distances
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'revision_ceus'
DEM = ROOT / 'data' / 'raw' / 'srtm_gs_focal150.tif'
N_BLOCKS, SIGMA, K_DEST = 200, 0.3, 5
MODE = sys.argv[1]
assert MODE in ('Mroute', 'Mdest')
D = OUT / f'mob_{MODE}'; (D / 'rutas').mkdir(parents=True, exist_ok=True)
for tmp in D.rglob('*.tmp'):
    tmp.unlink()


def sample_dem(x, y):
    import rasterio
    with rasterio.open(DEM) as s:
        from pyproj import Transformer
        lon, lat = Transformer.from_crs('EPSG:32719', s.crs, always_xy=True).transform(np.asarray(x), np.asarray(y))
        return np.array([v[0] for v in s.sample(zip(lon, lat))], dtype=float)


t0 = time.perf_counter()
G = load_projected_graph(ROOT / 'data' / 'raw' / 'red_peatonal_gran_santiago.graphml', 'EPSG:32719')
add_edge_canopy(G, ROOT / 'data' / 'processed' / 'canopy' / 'canopy_frac_3m_gran_santiago.tif')
igx = build_igraph(G)
ig = igx.ig_G
print(f'[{MODE}] grafo listo [{time.perf_counter() - t0:.0f}s]', flush=True)
w = pd.read_parquet(ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet')

if MODE == 'Mroute':
    rng = np.random.default_rng(2026)
    ig.es['cost'] = list(np.asarray(ig.es['length'], float) * np.exp(rng.normal(0, SIGMA, ig.ecount())))
    weight = 'cost'
else:
    weight = 'length'
    fpw = D / 'walkers_dest.parquet'
    if not fpw.exists():
        rng = np.random.default_rng(2027)
        # Gran Santiago files explicitly: config.ZONA may point to another zone (bug found 8-oct-2026)
        destinos = build_destinations(gpd.read_file(ROOT / 'data/raw/establecimientos_salud_gran_santiago.gpkg').to_crs(32719),
                                      gpd.read_file(ROOT / 'data/raw/comercio_gran_santiago.gpkg').to_crs(32719),
                                      gpd.read_file(ROOT / 'data/processed/destinations/verdes_points_gran_santiago.gpkg').to_crs(32719), G, 'EPSG:32719')
        assert len(destinos) > 10000, f'pocos destinos: {len(destinos)}'
        tabla = pd.read_csv(cfg.FP_EOD_DIST)
        new_id = np.empty(len(w), dtype=object); new_node = np.empty(len(w), dtype=object)
        for purpose, cand in destinos.groupby('purpose_group_model'):
            m = (w.purpose_group_model == purpose).to_numpy()
            if not m.any():
                continue
            cand = cand.reset_index(drop=True)
            tree = cKDTree(np.c_[cand.geometry.x, cand.geometry.y])
            target = sample_target_distances(tabla, purpose, w.loc[m, 'vuln_group'].to_numpy(), rng)
            xy = np.c_[w.loc[m, 'x_rep'], w.loc[m, 'y_rep']]
            k = min(1024, tree.n); idx = np.empty(m.sum(), dtype=int)
            for a in range(0, len(xy), 20000):
                dd, ii = tree.query(xy[a:a + 20000], k=k)
                order = np.argsort(np.abs(dd - target[a:a + 20000, None]), axis=1)[:, :K_DEST]
                pick = order[np.arange(len(order)), rng.integers(0, K_DEST, len(order))]
                idx[a:a + 20000] = ii[np.arange(len(ii)), pick]
            new_id[m] = cand.dest_id.to_numpy()[idx]; new_node[m] = cand.dest_node.to_numpy()[idx]
        w2 = w[['agent_id', 'origin_node']].copy(); w2['dest_id'] = new_id; w2['dest_node'] = new_node
        nodes = pd.DataFrame({'node': [n for n in igx.nodes_list], 'x': [G.nodes[n]['x'] for n in igx.nodes_list],
                              'y': [G.nodes[n]['y'] for n in igx.nodes_list]}).set_index('node')
        w2['x_dest'] = nodes.x.reindex(w2.dest_node).values; w2['y_dest'] = nodes.y.reindex(w2.dest_node).values
        tmp = fpw.with_suffix('.tmp'); w2.to_parquet(tmp); os.replace(tmp, fpw)
        dist = np.hypot(w2.x_dest - w.x_rep.values, w2.y_dest - w.y_rep.values); d0 = np.hypot(w.x_dest - w.x_rep, w.y_dest - w.y_rep)
        print(f'[{MODE}] distancia en línea recta mediana: nueva {np.median(dist):.0f} m vs principal {np.median(d0):.0f} m', flush=True)
        print(f'[{MODE}] destinos nuevos: {(w2.dest_node.values != w.dest_node.values).mean():.1%} de los caminantes cambian de destino', flush=True)
    w2 = pd.read_parquet(fpw)
    w = w.drop(columns=['dest_id', 'dest_node', 'x_dest', 'y_dest']).merge(w2.drop(columns='origin_node'), on='agent_id')

pairs = w[['origin_node', 'dest_node']].dropna().drop_duplicates()
origins = np.array(sorted(pairs.origin_node.unique()))
for b, orig in enumerate(np.array_split(origins, N_BLOCKS)):
    fp = D / 'rutas' / f'bloque_{b:04d}.parquet'
    if fp.exists():
        continue
    rows = []
    for origin, grp in pairs[pairs.origin_node.isin(orig)].groupby('origin_node'):
        dests = grp.dest_node.tolist()
        eps = ig.get_shortest_paths(igx.node_to_idx[origin], [igx.node_to_idx[d] for d in dests], weights=weight, output='epath')
        for d, ep in zip(dests, eps):
            if not ep:
                continue
            lens = np.asarray(ig.es[ep]['length'], float); can = np.asarray(ig.es[ep]['canopy_frac'], float)
            L = float(lens.sum())
            rows.append((origin, d, L, float((lens * can).sum() / L) if L > 0 else 0.0, np.asarray(ep, dtype=np.int32)))
    df = pd.DataFrame(rows, columns=['origin_node', 'dest_node', 'route_length_m', 'shade_route', 'edges'])
    tmp = fp.with_suffix('.tmp'); df.to_parquet(tmp); os.replace(tmp, fp)
    if b % 20 == 0:
        print(f'[{MODE}] bloque {b + 1}/{N_BLOCKS} [{time.perf_counter() - t0:.0f}s]', flush=True)

# ── walkers of the alternative layer ──
R = pd.concat([pd.read_parquet(f, columns=['origin_node', 'dest_node', 'route_length_m', 'shade_route'])
               for f in sorted((D / 'rutas').glob('bloque_*.parquet'))])
w = w.drop(columns=['route_length_m', 'shade_route']).merge(R, on=['origin_node', 'dest_node'], how='inner')
w = w[(w.route_length_m > 0) & (w.route_length_m <= cfg.UMBRAL_CAMINATA_M)]
if MODE == 'Mdest':
    xm, ym = (w.x_rep + w.x_dest) / 2, (w.y_rep + w.y_dest) / 2
    w['elev_route'] = (sample_dem(w.x_rep, w.y_rep) + sample_dem(w.x_dest, w.y_dest) + sample_dem(xm, ym)) / 3
    from src.simulador.scenario.sim_config import UHI_Z_REF_M
    w['uhi_x'] = w.elev_route - UHI_Z_REF_M
tmp = D / 'walkers.tmp'; w.to_parquet(tmp); os.replace(tmp, D / 'walkers.parquet')
print(f'[{MODE}] caminantes: {len(w):,} | largo mediano {w.route_length_m.median():.0f} m | sombra media {w.shade_route.mean():.3f}', flush=True)
print('LISTO', flush=True)
