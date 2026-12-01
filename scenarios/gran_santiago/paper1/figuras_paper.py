# -*- coding: utf-8 -*-
"""Paper 1 — Figures 2, 5, 6 and 7 (English labels), written as PDF to the paper's figures folder and as PNG here.
Categorical colours: reference palette order (blue, orange, aqua, yellow, magenta, green) + marker/linestyle as secondary
encoding; each strategy keeps the same colour in every panel."""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
GS = ROOT / 'scenarios' / 'gran_santiago'
MIT, VAL, BEN, P1 = GS / 'mitigacion', GS / 'validacion_v2', GS / 'banco_v7' / 'benchmark_unified', GS / 'paper1'
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False,
                     'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444'})
INK, MUTED = '#222222', '#777777'
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', magenta='#e87ba4', green='#008300')
STRAT = [('simulador', 'Simulated exposure (heat + mobility)', C['blue'], 'o', '-'),
         ('flujo', 'Older-adult walking flow (no heat)', C['orange'], 's', '--'),
         ('estatico', 'Static heat-vulnerability index', C['aqua'], '^', '-'),
         ('vulnerabilidad', 'Most vulnerable zones', C['yellow'], 'D', '-.'),
         ('sin_arboles', 'Lowest canopy', C['magenta'], 'v', ':')]
RAND = ('aleatorio', 'Random (3 draws)', '#9a9a9a')
BLUES = ['#86b6ef', '#2a78d6', '#104281']          # ordinal: low / medium / high vulnerability


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight'); fig.savefig(P1 / f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig); print('ok', name)


# ── Figure 2: intra-urban air temperature follows elevation, not LST ──
s = (BEN / 'calibracion_temperatura_sinca.txt').read_text(encoding='utf-8')
bias = pd.Series({k.strip(): float(v) for k, v in re.findall(r'\n([A-Za-zÁ-ú\' ]+?I?)\s{2,}(-?[\d.]+)', s.split('(media por estación, °C):')[1])})
el = pd.read_csv(BEN / 'sinca_elev.csv').set_index('estacion').elev_m.reindex(bias.index)
cells = pd.read_csv(BEN / 'hw_cells_af_final.csv')            # 500-m cells, afternoon traverses (regenerated 6-oct-2026)
an = cells.t - cells.t.mean()
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9))     # printed at the 5.4 in text width
a0 = bias - bias.mean()
ax[0].scatter(el, a0, s=28, color=C['blue'], edgecolor='white', linewidth=0.8, zorder=3)
b = np.polyfit(el, a0, 1); xx = np.linspace(el.min() - 20, el.max() + 20, 10)
ax[0].plot(xx, np.polyval(b, xx), color=INK, lw=1)
ax[0].set_xlabel('Station elevation (m)'); ax[0].set_ylabel('Hot-day $T_{max}$ anomaly (°C)')
ax[0].set_title(f'(a) SINCA ({len(a0)} stations)\nr = {np.corrcoef(el, a0)[0, 1]:.2f}', fontsize=9.5, loc='left')
for a_, x, lab in [(ax[1], cells.elev, 'Cell elevation (m)'), (ax[2], cells.lst, 'Cell Landsat LST (°C)')]:
    a_.scatter(x, an, s=7, color=C['blue'], alpha=0.45, edgecolor='none')
    a_.set_xlabel(lab); a_.set_ylabel('Afternoon anomaly (°C)')
bz = np.polyfit(cells.elev, an, 1); xe = np.linspace(cells.elev.min(), cells.elev.max(), 10)
ax[1].plot(xe, np.polyval(bz, xe), color=INK, lw=1)
ax[1].plot(xe, -0.0065 * (xe - cells.elev.mean()), color=INK, lw=1, ls='--')
ax[1].text(0.97, 0.95, f'solid: fit {1000 * bz[0]:.1f} °C km$^{{-1}}$' + '\n' + 'dashed: −6.5 °C km$^{-1}$', transform=ax[1].transAxes,
           ha='right', va='top', color=MUTED, fontsize=8)
r2e, r2l = np.corrcoef(cells.elev, an)[0, 1] ** 2, np.corrcoef(cells.lst, an)[0, 1] ** 2
ax[1].set_title(f'(b) Heat Watch vs elevation\n500-m cells, R² = {r2e:.2f}', fontsize=9.5, loc='left')
ax[2].set_title(f'(c) Heat Watch vs LST\n500-m cells, R² = {r2l:.2f}', fontsize=9.5, loc='left')
# what LST adds once elevation is known (same cells), shown in the panel so the reader does not read (c) as a rival predictor
X1 = np.column_stack([np.ones(len(cells)), cells.elev]); X2 = np.column_stack([X1, cells.lst])
rss = lambda X: np.sum((an - X @ np.linalg.lstsq(X, an, rcond=None)[0]) ** 2)
d_r2 = (rss(X1) - rss(X2)) / np.sum((an - an.mean()) ** 2)
ax[2].text(0.03, 0.95, f'LST and elevation are\ncorrelated: once elevation\nis known, LST adds\nonly {d_r2:.3f} to R²', transform=ax[2].transAxes,
           ha='left', va='top', fontsize=8, color=INK, bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#bbbbbb', lw=0.6))
plt.tight_layout(); save(fig, 'fig_airtemp')

# ── Figure 5: temporal evaluation ──
V = pd.read_csv(VAL / 'resultados_validacion_v2.csv')
pr = V[V.analisis == 'PRINCIPAL'].iloc[0]
rows = [('All 60+', pr)] + [(lab, V[(V.desenlace == d) & (V.indice == pr.indice)].iloc[0])
                            for lab, d in [('60–74', 'deaths_60-74'), ('75–84', 'deaths_75-84'), ('85+', 'deaths_85+')]]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={'width_ratios': [1, 1.4]})
for i, (lab, r) in enumerate(rows):
    ax[0].errorbar(i, r.RR_IQR, yerr=[[r.RR_IQR - r.IC_lo], [r.IC_hi - r.RR_IQR]], fmt='o', color=C['blue'] if i else INK,
                   ms=6, capsize=0, lw=1.6)
    ax[0].text(i + 0.12, r.RR_IQR, f'{r.RR_IQR:.3f}', va='center', fontsize=7.5, color=INK)
ax[0].axhline(1, color=MUTED, lw=0.8); ax[0].set_xticks(range(4)); ax[0].set_xticklabels([r[0] for r in rows])
ax[0].set_ylabel('Rate ratio per IQR of the index'); ax[0].set_xlim(-0.4, 3.6)
ax[0].set_title('(a) Mortality association by age', fontsize=9, loc='left')
U = V[V.indice.str.startswith('uniforme')].copy(); U['thr'] = U.indice.str.extract(r'(\d+)').astype(float)
ax[1].plot(U.thr, -np.log10(U.p_F), marker='o', color=C['blue'], lw=1.6, ms=5, label='Uniform threshold')
mean_thr = {'principal (NIOSH − 3)': 22.4, 'NIOSH − 1,5': 23.9, 'NIOSH sin ajuste': 25.4}
labs = {'principal (NIOSH − 3)': 'NIOSH − 3 °C (principal)', 'NIOSH − 1,5': 'NIOSH − 1.5 °C', 'NIOSH sin ajuste': 'NIOSH, no reduction'}
for (k, x), mk in zip(mean_thr.items(), ['*', 'D', 's']):
    r = V[V.indice == k].iloc[0]
    ax[1].scatter(x, -np.log10(r.p_F), marker=mk, s=60 if mk == '*' else 30, color=C['orange'], zorder=4, edgecolor='white', linewidth=0.6)
    ax[1].annotate(labs[k], (x, -np.log10(r.p_F)), xytext=(6, -2 if mk != '*' else 6), textcoords='offset points', fontsize=7.5, color=INK)
ax[1].axhline(-np.log10(0.05), color=MUTED, lw=0.8, ls='--'); ax[1].text(27.9, -np.log10(0.05) + 0.1, 'p = 0.05', ha='right', fontsize=7.5, color=MUTED)
ax[1].set_xlabel('WBGT threshold (°C; NIOSH variants at their walker-mean value)'); ax[1].set_ylabel('−log$_{10}$ p, index added to $T_{max}$')
ax[1].set_title('(b) Added information beyond daily $T_{max}$', fontsize=9, loc='left'); ax[1].legend(loc='upper left', fontsize=7.5)
plt.close(fig)   # Figure S1 (figS_temporal) is drawn by figuras_suplemento.py at the printed size of the supplement

# ── Figure 6: timing advice ──
H = pd.read_csv(MIT / 'resultados_horario.csv').set_index('variante')
order = [('manana_25', '25% to\nmorning'), ('manana_50', '50% to\nmorning'), ('manana_100', '100% to\nmorning'),
         ('tarde_50', '50% to\nevening'), ('mixto_50', '50% split')]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
x = np.arange(len(order)); wd = 0.26
for j, (g, lab) in enumerate([('baja', 'Low'), ('media', 'Medium'), ('alta', 'High')]):
    ax.bar(x + (j - 1) * (wd + 0.02), [H.loc[k, f'red_%_vuln_{g}'] for k, _ in order], wd, color=BLUES[j], label=f'{lab} vulnerability')
for i, (k, _) in enumerate(order):
    ax.text(i, H.loc[k, ['red_%_vuln_baja', 'red_%_vuln_media', 'red_%_vuln_alta']].max() + 0.8,
            f'gap {H.loc[k, "brecha_top5_bottom5"]:.2f}', ha='center', fontsize=7.5, color=MUTED)
ax.set_xticks(x); ax.set_xticklabels([o[1] for o in order]); ax.set_ylabel('Heat burden reduction (%)')
ax.set_title(f'Shifting midday trips (12–18 h); baseline gap {H.loc["base", "brecha_top5_bottom5"]:.2f}', fontsize=9, loc='left')
ax.legend(loc='upper left', fontsize=7.5); ax.set_ylim(0, H[['red_%_vuln_baja', 'red_%_vuln_media', 'red_%_vuln_alta']].values.max() + 4)
plt.tight_layout(); save(fig, 'figS_timing')

# ── Figure 7: tree targeting + robustness to the heat field ──
Aa = pd.read_csv(MIT / 'resultados_arbolado.csv')
Cc = pd.read_csv(MIT / 'resultados_campos.csv')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'width_ratios': [1, 1.15]})
r = Aa[Aa.estrategia == RAND[0]].sort_values('km')
ax[0].fill_between(r.km, r.evitada_pct_min, r.evitada_pct_max, color=RAND[2], alpha=0.25, lw=0)
ax[0].plot(r.km, r.evitada_pct, color=RAND[2], lw=1.6, marker='o', ms=4, label=RAND[1])
for k, lab, col, mk, ls in STRAT:
    g = Aa[Aa.estrategia == k].sort_values('km')
    ax[0].plot(g.km, g.evitada_pct, color=col, marker=mk, ls=ls, lw=1.8, ms=5, label=lab)
ax[0].set_xticks([100, 200, 400]); ax[0].set_xlabel('Street length planted (km; canopy raised to 50%)')
ax[0].set_ylabel('Heat burden averted, test days (%)'); ax[0].set_title('(a) Averted burden by targeting rule', fontsize=9, loc='left')
ax[0].legend(fontsize=7, loc='upper left')
fields = [('F0_alt', 'Elevation (principal)', 'o'), ('F1_heatwatch', 'Heat Watch map', 's'),
          ('F2_altx3', 'Elevation ×3', '^'), ('F3_lst', 'LST pattern ×3', 'D')]
rowsb = [('simulador', 'Simulated exposure'), ('flujo', 'Walking flow (no heat)'), ('estatico', 'Static index'),
         ('vulnerabilidad', 'Vulnerable zones'), ('sin_arboles', 'Lowest canopy'), ('aleatorio', 'Random')]
for yi, (k, lab) in enumerate(rowsb):
    for fi, (F, flab, mk) in enumerate(fields):
        kk = 'simulador_campo' if (k == 'simulador' and F != 'F0_alt') else k
        v = Cc[(Cc.campo == F) & (Cc.estrategia == kk) & (Cc.km == 400)].evitada_pct
        if len(v):
            ax[1].scatter(v.iloc[0], yi + (fi - 1.5) * 0.13, marker=mk, s=26, color=['#1f1f1f', '#555555', '#8a8a8a', '#bdbdbd'][fi],
                          edgecolor='#1f1f1f' if fi == 3 else 'white', linewidth=0.5, label=flab if yi == 0 else None, zorder=3)
ax[1].set_yticks(range(len(rowsb))); ax[1].set_yticklabels([r_[1] for r_ in rowsb]); ax[1].invert_yaxis()
ax[1].set_xlabel('Heat burden averted at 400 km (%)'); ax[1].grid(axis='y', visible=False)
ax[1].set_title('(b) Same comparison under four spatial heat fields', fontsize=9, loc='left')
ax[1].legend(fontsize=7, loc='lower right', title='Heat field', title_fontsize=7.5)
plt.tight_layout(); save(fig, 'figS_trees_fields')
