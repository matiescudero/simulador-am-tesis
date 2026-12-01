# -*- coding: utf-8 -*-
"""Main-text figure: streets selected for 400 km of new canopy by the walking-flow rule, the best street-level residential
rule and the zone-level vulnerability-greenness index (principal model), with the burden each averts on the test days.
Drawn at 7.2 in and printed at the 5.4 in text width."""
from pathlib import Path
import pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV = Path(__file__).resolve().parent
ROOT = REV.parents[2]
GS = REV.parent
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
plt.rcParams.update({'font.size': 10})
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'geometry']).to_crs(32719)
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
com = gpd.GeoDataFrame({'CUT': manz.CUT.values}, geometry=manz.geometry.buffer(40).values, crs=32719).dissolve('CUT')
com['geometry'] = com.geometry.buffer(-35).simplify(25)
S = pd.read_parquet(GS / 'mitigacion/arbolado/tramos_calle.parquet', columns=['calle', 'x', 'y'])
sel = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet')
T = pd.read_csv(REV / 'rev_resultados.csv')
P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none') & (T.km == 400)].drop_duplicates('rule', keep='last').set_index('rule')
srb = P[P.index.str.startswith('SR_')].burden_averted_pct.idxmax()
PAN = [('flujo', '(a) Walking flow', '#d9480f'), (srb, '(b) Street-level residential', '#0f8a5f'),
       ('estatico', '(c) Zone index', '#b07800')]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3), gridspec_kw={'wspace': 0.02})
for ax, (r, lab, col) in zip(axs, PAN):
    com.plot(ax=ax, color='#f1f1f1', edgecolor='#c4c4c4', lw=0.3)
    s = S[S.calle.isin(set(sel[(sel.rule == r) & (sel.km == 400)].calle))]
    ax.scatter(s.x, s.y, s=0.5, color=col, lw=0, rasterized=True)
    ax.set_axis_off(); ax.set_aspect('equal')
    ax.titletext = f'{lab}\n{P.loc[r, "burden_averted_pct"]:.1f}% averted'
fig.canvas.draw()
top = max(ax.get_position().y1 for ax in axs)
for ax in axs:                                   # titles at a common height (map extents differ slightly)
    pos = ax.get_position()
    fig.text((pos.x0 + pos.x1) / 2, top + 0.02, ax.titletext, ha='center', va='bottom', fontsize=9.5, color='#222222')
x0, y0 = com.total_bounds[2] - 9000, com.total_bounds[1] + 1500
axs[0].plot([x0, x0 + 5000], [y0, y0], color='#222222', lw=1.5); axs[0].text(x0 + 2500, y0 + 700, '5 km', ha='center', fontsize=8)
fig.savefig(FIG / 'fig_streets.pdf', bbox_inches='tight', dpi=600); fig.savefig(REV / 'fig_streets.png', dpi=170, bbox_inches='tight')
print('ok')
