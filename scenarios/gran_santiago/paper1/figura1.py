# -*- coding: utf-8 -*-
"""Paper 1 — Figure 1: (a) study area: simulated older-adult walking flow per street segment, municipalities, SINCA
stations and route elevation context; (b) schematic of the two-layer model and its evaluation / scenario uses."""
import glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
GS = ROOT / 'scenarios' / 'gran_santiago'
D = GS / 'mitigacion'
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
INK, MUTED = '#222222', '#777777'
plt.rcParams.update({'font.size': 10})    # drawn at 7.0 in, printed at the 5.4 in text width (≈ 0.77 scale → ~8 pt)

# ── walking flow per street segment ──
T = pd.read_parquet(D / 'rutas' / 'tramos.parquet', columns=['length', 'x', 'y', 'calle'])
w = pd.read_parquet(ROOT / 'artifacts' / 'gran_santiago_1a1_v7' / 'walkers.parquet', columns=['origin_node', 'dest_node'])
npair = w.groupby(['origin_node', 'dest_node']).size().rename('n').reset_index()
R = pd.concat([pd.read_parquet(f, columns=['origin_node', 'dest_node', 'edges']) for f in glob.glob(str(D / 'rutas' / 'bloque_*.parquet'))])
R = R.merge(npair, on=['origin_node', 'dest_node'])
ex = R[['n', 'edges']].explode('edges')
flow = ex.groupby(ex.edges.astype(int)).n.sum() * 2            # out and back
T['flow'] = flow.reindex(T.index).fillna(0).values
seg = T.groupby('calle').agg(x=('x', 'first'), y=('y', 'first'), flow=('flow', 'max')).reset_index()
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet')[['MANZENT', 'geometry']].to_crs(32719)
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
com = manz.dissolve('CUT')
est = pd.read_csv(GS / 'banco_v7/benchmark_unified/sinca_estaciones.csv', sep=';')

fig = plt.figure(figsize=(7.0, 8.0))
ax = fig.add_axes([0.0, 0.535, 0.80, 0.44])
com.boundary.plot(ax=ax, color='#bdbdbd', lw=0.5, zorder=1, rasterized=True)
s0 = seg[seg.flow == 0]
ax.scatter(s0.x, s0.y, s=0.04, color='#e3e3e3', lw=0, zorder=2, rasterized=True)
s1 = seg[seg.flow > 0].sort_values('flow')
sc = ax.scatter(s1.x, s1.y, s=0.08, c=np.log10(s1.flow), cmap='Blues', vmin=0, vmax=np.log10(s1.flow.quantile(0.995)),
                lw=0, zorder=3, rasterized=True)
ax.scatter(est.utm_e, est.utm_n, marker='^', s=50, color='#eb6834', edgecolor='white', lw=0.7, zorder=5, label='SINCA stations (9)')
ax.set_aspect('equal'); ax.set_axis_off()
cax = fig.add_axes([0.80, 0.62, 0.022, 0.27])
cb = fig.colorbar(sc, cax=cax)
cb.set_label('Older-adult walking trips per street\nsegment per weekday (log$_{10}$)', fontsize=9)
ax.legend(loc='upper left', fontsize=9, frameon=False)
ax.set_title('(a) Gran Santiago: simulated walking flow of older adults', fontsize=10.5, loc='left')
x0, y0 = com.total_bounds[2] - 9000, com.total_bounds[1] + 1500
ax.plot([x0, x0 + 5000], [y0, y0], color=INK, lw=2); ax.text(x0 + 2500, y0 + 500, '5 km', ha='center', fontsize=9)

# ── schematic ──
bx = fig.add_axes([0.0, 0.0, 1.0, 0.50]); bx.set_xlim(-0.25, 10.25); bx.set_ylim(-0.45, 10); bx.axis('off')
bx.set_title('(b) Model structure: from inputs to competing decisions', fontsize=10.5, loc='left')
def box(x, y, w, h, title, body, fc):
    bx.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.15', fc=fc, ec='#9a9a9a', lw=0.8, clip_on=False))
    bx.text(x + 0.15, y + h - 0.25, title, fontsize=10, weight='bold', va='top', color=INK)
    bx.text(x + 0.15, y + h - 0.85, body, fontsize=9.3, va='top', color=INK, linespacing=1.3)
def arrow(x1, y1, x2, y2):
    bx.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1))
box(0.05, 6.4, 4.75, 3.45, 'Mobility layer (built once)',
    'Census 2024: 1 agent per resident 60+\nEOD 2012: who walks (logit), purpose,\n   distance, departure time\nOSM network: shortest-path routes\nPer route: length, elevation, canopy', '#eaf2fc')
box(5.15, 6.4, 4.8, 3.45, 'Thermal layer (per day)',
    'ERA5-Land/ERA5 hourly weather\n+ station bias correction (SINCA)\n+ elevation lapse rate, 12–20 h\nWBGT sun / shade (Liljegren)\nshade-weighted by route canopy', '#fdeee6')
box(1.9, 3.35, 6.2, 2.3, 'Agent-based simulation (1-min steps)',
    'walk out → dwell → walk back\nheat burden = Σ max(0, WBGT − θ_age) Δt\nθ_age = NIOSH RAL(M) − 3 °C', '#f2f2f2')
box(0.05, 0.05, 3.1, 2.6, 'Credibility tests', 'air temperature\n(SINCA, Heat Watch);\nmobility (EOD);\nmortality, ER visits', '#ffffff')
box(3.45, 0.05, 3.1, 2.6, 'Exposure & disparity', 'burden per older adult;\nstatic vs dynamic\npriorities; role of\nthe heat field', '#ffffff')
box(6.85, 0.05, 3.1, 2.6, 'Decision experiment', 'competing shade rules\n(static, flow, hybrid,\nfull exposure);\nrobustness; timing', '#fdf3d6')
arrow(2.4, 6.3, 3.6, 5.75); arrow(7.6, 6.3, 6.4, 5.75)
for xc in (1.6, 5.0, 8.4):
    arrow(5.0, 3.25, xc, 2.8)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / 'fig_framework.pdf', bbox_inches='tight', dpi=300)
fig.savefig(GS / 'paper1' / 'fig_framework.png', bbox_inches='tight', dpi=150)
print('ok Figure_1', f'segmentos con flujo: {(seg.flow > 0).mean():.1%}', f'max {seg.flow.max():.0f}')
