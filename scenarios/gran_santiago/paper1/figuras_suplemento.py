# -*- coding: utf-8 -*-
"""Paper 1 — figures of the Supplementary Material, drawn at the printed width of the supplement (16 cm) so that the
text in the figures is the size it will have on the page (8–9 pt). Uses saved results only:
  figS_temporal  validacion_v2/resultados_validacion_v2.csv"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
GS = ROOT / 'scenarios' / 'gran_santiago'
VAL, P1 = GS / 'validacion_v2', GS / 'paper1'
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
W = 6.3                                                         # inches = 16 cm, the text width of supplementary.tex
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'legend.frameon': False, 'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444',
                     'pdf.fonttype': 42})
INK, MUTED = '#222222', '#777777'
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100')


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf'); fig.savefig(P1 / f'{name}.png', dpi=200)
    plt.close(fig); print('ok', name)


# ── Figure S1: temporal evaluation ──
V = pd.read_csv(VAL / 'resultados_validacion_v2.csv')
pr = V[V.analisis == 'PRINCIPAL'].iloc[0]
rows = [('All 60+', pr)] + [(lab, V[(V.desenlace == d) & (V.indice == pr.indice)].iloc[0])
                            for lab, d in [('60–74', 'deaths_60-74'), ('75–84', 'deaths_75-84'), ('85+', 'deaths_85+')]]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={'width_ratios': [1, 1.35]}, layout='constrained')
for i, (lab, r) in enumerate(rows):
    ax[0].errorbar(i, r.RR_IQR, yerr=[[r.RR_IQR - r.IC_lo], [r.IC_hi - r.RR_IQR]], fmt='o', color=C['blue'] if i else INK, ms=5.5, capsize=0, lw=1.6)
    ax[0].text(i + 0.14, r.RR_IQR, f'{r.RR_IQR:.3f}', va='center', fontsize=8, color=INK)
ax[0].axhline(1, color=MUTED, lw=0.8); ax[0].set_xticks(range(4)); ax[0].set_xticklabels([r[0] for r in rows])
ax[0].set_ylabel('Rate ratio per IQR of the burden'); ax[0].set_xlim(-0.4, 3.75); ax[0].set_xlabel('Age at death')
ax[0].set_title('(a) Association with mortality, by age', loc='left')
U = V[V.indice.str.startswith('uniforme')].copy(); U['thr'] = U.indice.str.extract(r'(\d+)').astype(float)
y = lambda p: -np.log10(p)
ax[1].plot(U.thr, y(U.p_F), marker='o', color=C['blue'], lw=1.6, ms=4.5, label='Uniform threshold')
# NIOSH-based thresholds, placed at the mean threshold of the walkers; labels set clear of the line
nio = [('principal (NIOSH − 3)', 22.4, 'NIOSH − 3 °C (principal)', '*', (9, -8), 'left'),
       ('NIOSH − 1,5', 23.9, 'NIOSH − 1.5 °C', 'D', (8, -9), 'left'), ('NIOSH sin ajuste', 25.4, 'NIOSH,\nno reduction', 's', (8, -13), 'left')]
for k, x, lab, mk, off, ha in nio:
    r = V[V.indice == k].iloc[0]
    ax[1].scatter(x, y(r.p_F), marker=mk, s=95 if mk == '*' else 34, color=C['orange'], zorder=4, edgecolor='white', linewidth=0.6,
                  label='NIOSH-based threshold' if mk == 'D' else None)
    ax[1].annotate(lab, (x, y(r.p_F)), xytext=off, textcoords='offset points', fontsize=8, color=INK, ha=ha, va='center', linespacing=1.05)
ax[1].axhline(y(0.05), color=MUTED, lw=0.8, ls='--'); ax[1].text(28.15, y(0.05) + 0.08, 'p = 0.05', ha='right', va='bottom', fontsize=8, color=MUTED)
ax[1].set_xlabel('WBGT threshold (°C)'); ax[1].set_ylabel('−log$_{10}$ p (burden added to $T_{max}$)')
ax[1].set_xlim(21.6, 28.3); ax[1].set_ylim(0, 4.4)
ax[1].set_title('(b) Information added to daily $T_{max}$', loc='left'); ax[1].legend(loc='upper left', handlelength=1.6)
save(fig, 'figS_temporal')

# The exposure decomposition (former Figure S2) is reported as a table (make_suplementario.py, tab:s-decomp).
