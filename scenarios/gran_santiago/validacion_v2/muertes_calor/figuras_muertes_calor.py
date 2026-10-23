# -*- coding: utf-8 -*-
"""Presentable figures (Spanish) from muertes_calor.py outputs: (1) main map + ranking, (2) decomposition baseline × relative
effect = heat deaths, (3) dialogue with the simulator (tests A–C)."""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2' / 'muertes_calor'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
F = pd.read_pickle(OUT / 'muertes_calor_figdata.pkl'); M = F['M']
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'geometry'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
com = gpd.GeoDataFrame({'CUT': manz.CUT.values}, geometry=manz.to_crs(32719).geometry.buffer(40).values, crs=32719).dissolve('CUT')
com['geometry'] = com.geometry.buffer(-35)
G = com.join(M)
SRC = 'Fuente: defunciones DEIS (causas naturales, residentes 60+), Censo 2024, ERA5-Land. Efecto del calor estimado con 28 veranos (1997–2026 sin 2020–22); tasas en 2015–2026.'


def cmap_map(ax, col, cmap, vmin, vmax, label, title, labels=0):
    G.plot(column=col, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor='white', lw=0.6, legend=True,
           legend_kwds={'shrink': 0.55, 'label': label})
    ax.set_axis_off(); ax.set_title(title, fontsize=11, loc='left')
    for c in M[col].sort_values(ascending=False).index[:labels]:
        p = G.loc[c].geometry.representative_point(); ax.annotate(M.loc[c, 'comuna'], (p.x, p.y), fontsize=8, ha='center',
                                                                   bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))


# ── Figure 1: main ──
fig, ax = plt.subplots(1, 2, figsize=(13, 7.2), gridspec_kw={'width_ratios': [1.15, 1]})
cmap_map(ax[0], 'eb', 'YlOrRd', 0.15, M.eb.max(), 'muertes por calor por 1.000 adultos mayores por verano',
         'Muertes atribuibles al calor, por comuna de residencia\n(adultos mayores de 60+, ajustado por edad)', labels=6)
s = M.sort_values('eb'); y = np.arange(len(s))
ax[1].hlines(y, s.eb_lo, s.eb_hi, color='#f4a582', lw=2.5)
ax[1].scatter(s.eb, y, color='#b2182b', s=28, zorder=3, label='estimación (suavizada)')
ax[1].scatter(s.raw, y, color='#999999', s=10, marker='x', zorder=2, label='sin suavizar')
ax[1].axvline(M.n_ad.sum() / (M.n_ad / M.eb).sum(), color='k', lw=0.7, ls='--', label='ciudad')
ax[1].set_yticks(y); ax[1].set_yticklabels(s.comuna, fontsize=8.5)
ax[1].set_xlabel('muertes por calor por 1.000 AM por verano (IC 95%)'); ax[1].legend(fontsize=8.5, loc='lower right', frameon=False)
ax[1].set_xlim(-0.1, 1.25)
ax[1].set_title(f'≈ {M.n_ad.sum():.0f} muertes por calor por verano en Gran Santiago', fontsize=11, loc='left')
fig.text(0.01, 0.01, SRC, fontsize=7.5, color='#555555')
fig.savefig(OUT / 'fig1_muertes_calor.png', dpi=170, bbox_inches='tight'); plt.close(fig)

# ── Figure 2: decomposition ──
fig, ax = plt.subplots(1, 3, figsize=(16, 6.2))
cmap_map(ax[0], 'base', 'Purples', M.base.quantile(.02), M.base.max(), 'muertes por 1.000 AM por verano',
         '(1) Mortalidad de base en verano\n(todas las causas naturales, ajustada por edad)', labels=3)
cmap_map(ax[1], 'rel_eb', 'Oranges', 0, 3, '% más muertes por cada °C sobre 25,5 °C',
         '(2) Efecto relativo del calor\n(casi igual en todas las comunas)')
cmap_map(ax[2], 'eb', 'YlOrRd', 0.15, M.eb.max(), 'muertes por calor por 1.000 AM por verano',
         '(3) Muertes por calor\n= (1) × (2) × días calurosos', labels=3)
for x, t in [(0.395, '×'), (0.705, '=')]:
    fig.text(x, 0.5, t, fontsize=34, ha='center', va='center', color='#444444')
fig.text(0.01, 0.02, 'El calor aumenta la mortalidad en una proporción parecida en todas las comunas (≈ +1,5% por °C ajustado por edad; '
         '+1% a los 60–74, +2% a los 75–84, +3% a los 85+).\nComo multiplica una mortalidad de base desigual, las muertes por calor se concentran '
         'donde ya hay más fragilidad (correlación 0,73 con la mortalidad de base).\n' + SRC, fontsize=8.5, color='#333333')
fig.savefig(OUT / 'fig2_descomposicion.png', dpi=150, bbox_inches='tight'); plt.close(fig)

# ── Figure 3: simulator ──
fig = plt.figure(figsize=(16, 9.5))
a1, a2 = fig.add_axes([0.0, 0.42, 0.27, 0.55]), fig.add_axes([0.27, 0.42, 0.27, 0.55])
a3, a4 = fig.add_axes([0.6, 0.57, 0.36, 0.38]), fig.add_axes([0.6, 0.08, 0.36, 0.38])
cmap_map(a1, 'k', 'RdYlBu_r', 0.7, 1.3, 'carga relativa (1 = ciudad)', 'SIMULADOR: carga de calor al caminar\npor adulto mayor (k)')
cmap_map(a2, 'eb', 'YlOrRd', 0.15, M.eb.max(), 'por 1.000 AM por verano', 'DEIS: muertes por calor\n(ajustado por edad)')
a3.scatter(M.k, M.eb, color='#b2182b', s=30)
for c in M.index:
    if M.loc[c, 'eb'] > 0.42 or M.loc[c, 'k'] < 0.85 or M.loc[c, 'k'] > 1.15:
        a3.annotate(M.loc[c, 'comuna'], (M.loc[c, 'k'], M.loc[c, 'eb']), fontsize=7.5, xytext=(3, 2), textcoords='offset points')
a3.set_xlabel('carga simulada al caminar (k)'); a3.set_ylabel('muertes por calor por 1.000 AM')
a3.set_title(f'Prueba A: ¿más carga simulada, más muertes por calor?  Spearman {F["rA"]:+.2f} (p = {F["pA"]:.2f})', fontsize=10, loc='left')
rk = lambda v: pd.Series(v).rank().values
rz = rk(M.base); ex = rk(M.k) - np.polyval(np.polyfit(rz, rk(M.k), 1), rz); ey = rk(M.eb) - np.polyval(np.polyfit(rz, rk(M.eb), 1), rz)
a4.scatter(ex, ey, color='#4a3aa7', s=30); a4.axhline(0, color='#999999', lw=0.6); a4.axvline(0, color='#999999', lw=0.6)
a4.set_xlabel('carga simulada (rango), descontada la mortalidad de base'); a4.set_ylabel('muertes por calor (rango),\ndescontada la mortalidad de base')
a4.set_title(f'Prueba B: ¿agrega algo más allá de la fragilidad?  Spearman parcial {F["rB"]:+.2f} (p = {F["pB"]:.2f})', fontsize=10, loc='left')
res = (OUT / 'muertes_calor_resultados.txt').read_text(encoding='utf-8')
c_line = [l for l in res.splitlines() if 'residencia (principal)' in l][0].strip()
fig.text(0.01, 0.33, 'Prueba C: ¿la temperatura local del modelo (corregida por altitud) explica mejor las muertes\n'
         'que una sola temperatura para la ciudad?\n' + c_line.replace('residencia (principal): ', '→ ') +
         '\n\nLectura: la carga al caminar que simula el modelo no se relaciona con las muertes por calor por comuna,\n'
         'ni sola ni descontando la fragilidad, y la temperatura local por altitud no mejora el ajuste.\n'
         'Las muertes por calor siguen sobre todo a la mortalidad de base (fragilidad), no a la exposición al caminar.',
         fontsize=10, va='top')
fig.savefig(OUT / 'fig3_simulador.png', dpi=140, bbox_inches='tight'); plt.close(fig)
print('ok')
