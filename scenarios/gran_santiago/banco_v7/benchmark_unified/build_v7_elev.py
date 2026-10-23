# -*- coding: utf-8 -*-
"""Invariant layer v7 = v6 + route elevation. elev_route = mean SRTM elevation (smoothed 150 m) at origin, midpoint and
destination of the straight line origin→destination; uhi_x = elev_route − UHI_Z_REF_M (mean elevation of the 9 SINCA
stations). v6 is left untouched."""
import shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import UHI_Z_REF_M
SP = Path(__file__).parent
SRC, DST = ROOT / 'artifacts' / 'gran_santiago_1a1_v6', ROOT / 'artifacts' / 'gran_santiago_1a1_v7'

ev = pd.read_csv(SP / 'elev_points_values.csv')
key = lambda x, y: np.round(x).astype(np.int64) * 10_000_000 + np.round(y).astype(np.int64)
lut = pd.Series(ev.elev.values, index=key(ev.x.values, ev.y.values))
lut = lut[~lut.index.duplicated()]
w = pd.read_parquet(SRC / 'walkers.parquet')
x0, y0, x1, y1 = (w[c].to_numpy(float) for c in ['x_rep', 'y_rep', 'x_dest', 'y_dest'])
e0 = lut.reindex(key(x0, y0)).values
e1 = lut.reindex(key(x1, y1)).values
em = lut.reindex(key((x0 + x1) / 2, (y0 + y1) / 2)).values
w['elev_route'] = np.nanmean(np.column_stack([e0, em, e1]), axis=1)
w['uhi_x'] = (w.elev_route - UHI_Z_REF_M).fillna(0.0)
DST.mkdir(exist_ok=True)
w.to_parquet(DST / 'walkers.parquet')
shutil.copy2(SRC / 'route_pairs.parquet', DST / 'route_pairs.parquet')
print(f'sin altitud: {int(w.elev_route.isna().sum())} de {len(w)}')
print('altitud de ruta (m):', w.elev_route.describe().round(0).to_dict())
print('ΔT tarde (−6,5 °C/km) p5/p50/p95:', np.round(np.percentile(-0.0065 * w.uhi_x, [5, 50, 95]), 2))
print(w.groupby('vuln_group').elev_route.mean().round(0).to_string())
