# -*- coding: utf-8 -*-
"""Paper 1, claim C1 — exposure decomposition (protocolo_descomposicion.md). Zone-level burden per older adult
B = P (walkers / older adults) x M (walking minutes per walker) x I (degree-minutes per walking minute); variance shares
of log B (N-weighted); R2 of B under each field vs the FLAT counterfactual (no spatial hazard variation).
Also: comparison with the classic static index (zone level) and Figures 3-4 for the paper (English labels).
Writes descomp_resultados.txt/.csv, descomp_zonas.parquet and figures in the paper folder."""
import glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
P = ROOT / 'scenarios' / 'gran_santiago' / 'paper1'
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
FIELDS = ['F0_alt', 'F1_heatwatch', 'F2_altx3', 'F3_lst', 'FLAT']
LABEL = {'F0_alt': 'Elevation (principal)', 'F1_heatwatch': 'Heat Watch map', 'F2_altx3': 'Elevation ×3',
         'F3_lst': 'LST pattern (×3 contrast)', 'FLAT': 'No spatial variation'}
NMIN = 50

manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet')[
    ['MANZENT', 'n_per', 'n_edad_60_mas', 'indice_vulnerabilidad', 'vuln_group', 'ndvi_norm', 'geometry']]
manz['ZONA'] = manz.MANZENT.astype('int64') // 1000
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet', columns=['agent_id', 'MANZENT'])
w['ZONA'] = w.MANZENT.astype('int64') // 1000
w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)


def wcov(x, y, wt):
    mx, my = np.average(x, weights=wt), np.average(y, weights=wt)
    return np.average((x - mx) * (y - my), weights=wt)


def zone_table(F, unit):
    fs = glob.glob(str(P / 'descomp' / F / '*.parquet'))
    R = pd.concat([pd.read_parquet(f) for f in fs]).groupby('agent_id')[['heat_load', 'walk_min']].mean()
    a = w.join(R, on='agent_id')
    g = a.groupby(unit).agg(n_walk=('agent_id', 'size'), M=('walk_min', 'sum'), H=('heat_load', 'sum'))
    g['N'] = manz.groupby(unit).n_edad_60_mas.sum().reindex(g.index)
    g = g[g.N >= NMIN]
    g['B'], g['P'], g['Mw'], g['I'] = g.H / g.N, g.n_walk / g.N, g.M / g.n_walk, g.H / g.M
    return g, len(fs)


lines, rows, Z = [], [], {}
for unit in ['ZONA', 'CUT']:
    tabs = {}
    for F in FIELDS:
        g, nf = zone_table(F, unit)
        tabs[F] = g
        pos = g[(g.B > 0) & (g.P > 0)]
        lb = np.log(pos.B)
        v = wcov(lb, lb, pos.N)
        sh = {k: wcov(np.log(pos[k]), lb, pos.N) / v for k in ['P', 'Mw', 'I']}
        rows.append(dict(unidad=unit, campo=F, corridas=nf, unidades=len(g), con_carga=len(pos),
                         carga_media=np.average(g.B, weights=g.N), cv_carga=np.sqrt(wcov(g.B, g.B, g.N)) / np.average(g.B, weights=g.N),
                         s_participacion=sh['P'], s_duracion=sh['Mw'], s_intensidad=sh['I']))
    for F in FIELDS[:-1]:
        j = tabs[F][['B', 'N']].join(tabs['FLAT'][['B']], rsuffix='_flat')
        r = wcov(j.B, j.B_flat, j.N) / np.sqrt(wcov(j.B, j.B, j.N) * wcov(j.B_flat, j.B_flat, j.N))
        rs = j.B.rank().corr(j.B_flat.rank())
        lines.append(f'[{unit}] {F} vs FLAT: r = {r:.3f}, R² = {r * r:.3f}, Spearman = {rs:.3f}')
        for x in rows:
            if x['unidad'] == unit and x['campo'] == F:
                x['R2_vs_FLAT'], x['spearman_vs_FLAT'] = r * r, rs
    Z[unit] = tabs
out = pd.DataFrame(rows)

# ── static index (zone level, as in the tree-targeting 'estatico' strategy) ──
z = lambda s: (s - s.mean()) / s.std()
m = manz[manz.n_per > 0].copy()
m['E1'] = z(1 - m.ndvi_norm) + z(m.n_edad_60_mas / m.n_per) + z(m.indice_vulnerabilidad)
e1 = m.groupby('ZONA').apply(lambda d: np.average(d.E1, weights=d.n_edad_60_mas + 1e-9)).rename('E1')
vz = m.groupby('ZONA').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9)).rename('p_vuln_alta')
zt = Z['ZONA']['F0_alt'].join(e1).join(vz).join(Z['ZONA']['FLAT'][['B']].rename(columns={'B': 'B_flat'}))
for F in ['F1_heatwatch', 'F2_altx3', 'F3_lst']:
    zt[f'B_{F}'] = Z['ZONA'][F].B
rs_e1 = zt.B.rank().corr(zt.E1.rank())
top = zt.B.rank(pct=True) >= 0.8; tope = zt.E1.rank(pct=True) >= 0.8
lines.append(f'[ZONA] Spearman(carga simulada F0, índice estático E1) = {rs_e1:.3f} | '
             f'zonas en el 20% superior de ambos: {100 * (top & tope).sum() / top.sum():.0f}% del 20% superior simulado')
lines.append(f'[ZONA] Spearman(carga F0, % de mayores en manzanas de vulnerabilidad alta) = {zt.B.rank().corr(zt.p_vuln_alta.rank()):.3f}')
zt.to_parquet(P / 'descomp_zonas.parquet')
pd.set_option('display.width', 220)
txt = out.round(3).to_string(index=False) + '\n\n' + '\n'.join(lines)
print(txt)
out.to_csv(P / 'descomp_resultados.csv', index=False)
(P / 'descomp_resultados.txt').write_text(txt, encoding='utf-8')

# ── Figure 3: simulated burden vs static index (zones) ──
zg = manz[['ZONA', 'geometry']].dissolve('ZONA').join(zt[['B', 'E1']], how='inner').to_crs(32719)
FIG.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.2))     # printed at the 5.4 in text width
for a_, col, ttl, lab in [(ax[0], 'B', '(a) Simulated walking heat burden', '°C·min above threshold per older adult per day'),
                          (ax[1], 'E1', '(b) Static vulnerability–greenness index', 'index (z-score sum)')]:
    q = zg[col].rank(pct=True)
    zg.assign(q=q).plot(column='q', cmap='cividis', ax=a_, linewidth=0, legend=True, rasterized=True,
                        legend_kwds={'shrink': 0.6, 'label': 'percentile across zones'})
    a_.set_title(ttl, fontsize=9.5, loc='left'); a_.set_axis_off()
fig.text(0.5, 0.14, f'Census zones with ≥{NMIN} older adults. Spearman rank correlation between panels: {rs_e1:.2f}', ha='center', fontsize=8.5)
fig.savefig(FIG / 'fig_map.pdf', bbox_inches='tight', dpi=300); fig.savefig(P / 'fig_map.png', dpi=150, bbox_inches='tight')

# ── Figure 4: decomposition ──
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].scatter(zt.B_flat, zt.B, s=np.clip(zt.N / 40, 2, 40), alpha=0.5, color='#3b528b', edgecolor='none')
lim = [0, np.nanpercentile(np.r_[zt.B, zt.B_flat], 99.5)]
ax[0].plot(lim, lim, color='0.4', lw=0.8, ls='--'); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
r2 = out[(out.unidad == 'ZONA') & (out.campo == 'F0_alt')].R2_vs_FLAT.iloc[0]
ax[0].set_xlabel('Burden without spatial heat variation (°C·min)'); ax[0].set_ylabel('Burden, principal model (°C·min)')
ax[0].set_title(f'(a) Census zones; R² = {r2:.2f}', fontsize=10)
d = out[out.unidad == 'ZONA'].set_index('campo').loc[FIELDS]
bottom = np.zeros(len(d))
for k, lab, c in [('s_participacion', 'Participation (walkers per older adult)', '#440154'),
                  ('s_duracion', 'Duration (minutes per walker)', '#21918c'),
                  ('s_intensidad', 'Intensity (excess °C per walking minute)', '#fde725')]:
    ax[1].barh([LABEL[f] for f in d.index], d[k], left=bottom, color=c, label=lab, edgecolor='white')
    bottom += d[k].values
ax[1].set_xlabel('Share of between-zone variance of log burden'); ax[1].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
ax[1].set_title('(b) Decomposition by spatial heat field', fontsize=10); ax[1].invert_yaxis()
plt.tight_layout()
fig.savefig(FIG / 'figS_decomp.pdf', bbox_inches='tight'); fig.savefig(P / 'figS_decomp.png', dpi=150, bbox_inches='tight')
print('figuras guardadas')
