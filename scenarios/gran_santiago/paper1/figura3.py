# -*- coding: utf-8 -*-
"""Paper 1 — Figure 3: agreement between the top-20% census zones by simulated walking heat burden (principal model, 15
heat-wave days) and by the static vulnerability–greenness index. Zone values from descomp_analisis.py (descomp_zonas.parquet).
Drawn at 6.0 in and printed at the 5.4 in text width."""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
P1 = ROOT / 'scenarios' / 'gran_santiago' / 'paper1'
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
plt.rcParams.update({'font.size': 10})
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'geometry']).to_crs(32719)
manz['ZONA'] = manz.MANZENT.astype('int64') // 1000
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
z = pd.read_parquet(P1 / 'descomp_zonas.parquet')
zg = manz[['ZONA', 'geometry']].dissolve('ZONA').join(z[['B', 'E1']], how='inner')
com = gpd.GeoDataFrame({'CUT': manz.CUT.values}, geometry=manz.geometry.buffer(40).values, crs=32719).dissolve('CUT')
com['geometry'] = com.geometry.buffer(-35).simplify(25)
tb, te = zg.B >= zg.B.quantile(0.8), zg.E1 >= zg.E1.quantile(0.8)
cat = np.select([tb & te, tb & ~te, ~tb & te], ['both', 'sim', 'idx'], 'none')
COL = {'sim': '#e8590c', 'idx': '#1c7ed6', 'both': '#5b3a8c', 'none': '#ececec'}
n = {k: int((cat == k).sum()) for k in COL}
fig, ax = plt.subplots(figsize=(6.0, 5.6))
com.plot(ax=ax, color='#ececec', lw=0)                                   # zones with < 50 older adults stay light grey
zg.assign(c=cat).plot(color=[COL[c] for c in cat], ax=ax, lw=0, rasterized=True)
com.boundary.plot(ax=ax, color='#8c8c8c', lw=0.4)
ax.set_axis_off(); ax.set_aspect('equal')
ax.legend([Patch(color=COL[k]) for k in ['sim', 'idx', 'both', 'none']],
          [f'Top 20% for walking heat burden only ({n["sim"]} zones)', f'Top 20% for the static index only ({n["idx"]})',
           f'Top 20% for both ({n["both"]})', 'Neither'], loc='upper left', bbox_to_anchor=(0.0, 0.02), fontsize=9, frameon=False)
x0, y0 = com.total_bounds[2] - 9000, com.total_bounds[1] + 1500
ax.plot([x0, x0 + 5000], [y0, y0], color='#222222', lw=1.5); ax.text(x0 + 2500, y0 + 600, '5 km', ha='center', fontsize=8.5)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / 'fig_map.pdf', bbox_inches='tight', dpi=600); fig.savefig(P1 / 'fig_map.png', dpi=150, bbox_inches='tight')
print('ok', n)
