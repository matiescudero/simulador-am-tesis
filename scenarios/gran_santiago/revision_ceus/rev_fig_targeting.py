# -*- coding: utf-8 -*-
"""Main-text figure: (a) heat burden averted by every targeting rule and budget as a dot plot (one row per rule, dot size =
street length planted; principal configuration, test days), (b) walkers gaining shade at 400 km. Colours as in fig_decision.
Drawn at 7.0 in and printed at the 5.4 in text width."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
REV = Path(__file__).resolve().parent
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})
T = pd.read_csv(REV / 'rev_resultados.csv')
P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none')].drop_duplicates(['rule', 'km'], keep='last')
small = pd.read_csv(REV / 'presupuesto_chico_resultados.csv')                    # 20-km budget (rev_presupuesto_chico.py)
P = pd.concat([P, small[['rule', '20']].rename(columns={'20': 'burden_averted_pct'}).assign(km=20)], ignore_index=True)
V = P.pivot_table(index='rule', columns='km', values='burden_averted_pct')
srb = P[(P.km == 400) & P.rule.str.startswith('SR_')].sort_values('burden_averted_pct').rule.iloc[-1]
GROUPS = [('Mobility rules', [('flujo', 'Walking flow (no heat)', '#eb6834'), ('simulador_principal', 'Full exposure (flow + heat)', '#2a78d6'),
                              ('hyb_l3', 'Hybrid flow × vulnerability (λ=3)', '#4a3aa7')]),
          ('Static rules', [(srb, 'Best street-level residential', '#1baf7a'), ('estatico', 'Zone vulnerability–greenness index', '#eda100'),
                            ('vulnerabilidad', 'Zone vulnerability', '#e87ba4')]),
          ('Reference rules', [('sin_arboles', 'Lowest canopy', '#008300'), ('aleatorio_1', 'Random', '#9a9a9a')])]
KM, SZ = [20, 100, 200, 400], [16, 34, 58, 92]

# row positions: a header row for each group, then one row per rule
rows, ticks, labels, styles = [], [], [], []
y = 0.0
for g, rules in GROUPS:
    ticks.append(y); labels.append(g); styles.append('header'); y += 0.85
    for r, lab, col in rules:
        rows.append((y, r, lab, col)); ticks.append(y); labels.append(lab); styles.append('rule'); y += 1.0
    y += 0.25
ymax = y

fig = plt.figure(figsize=(7.0, 7.6))
ax = [fig.add_axes([0.40, 0.555, 0.57, 0.385]), fig.add_axes([0.40, 0.10, 0.57, 0.33])]

# (a) dot plot
for yy, r, lab, col in rows:
    xs = [V.loc[r, k] for k in KM]
    ax[0].plot(xs, [yy] * 4, color=col, lw=1.3, alpha=0.45, zorder=1)
    ax[0].scatter(xs, [yy] * 4, s=SZ, color=col, edgecolor='white', linewidth=0.6, zorder=2)
ax[0].set_yticks(ticks); ax[0].set_yticklabels(labels, fontsize=9)
for t, st in zip(ax[0].get_yticklabels(), styles):
    if st == 'header':
        t.set_fontstyle('italic'); t.set_color('#555555')
ax[0].tick_params(axis='y', length=0)
ax[0].set_ylim(ymax - 0.1, -0.6); ax[0].set_xlim(-0.25, 10)
ax[0].grid(axis='y', visible=False); ax[0].spines['left'].set_visible(False)
ax[0].set_xlabel('Heat burden averted, test days (%)')
handles = [Line2D([], [], ls='', marker='o', markersize=np.sqrt(s), color='#777777', markeredgecolor='white') for s in SZ]
ax[0].legend(handles, [f'{k} km' for k in KM], title='Street length planted', title_fontsize=8.5, fontsize=8.5,
             loc='lower right', ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
fig.text(0.01, 0.985, '(a) Exposure averted by rule and budget', fontsize=10.5, va='top')

# (b) who benefits, same rules and order (group headers left blank)
g4 = P[P.km == 400].set_index('rule')
yb = [yy for yy, *_ in rows]
cols = [c for *_, c in rows]
ax[1].barh(np.array(yb) - 0.2, [g4.loc[r, 'walkers_benefiting_pct'] for _, r, _, _ in rows], 0.38, color=cols)
ax[1].barh(np.array(yb) + 0.2, [g4.loc[r, 'highvuln_benefiting_pct'] for _, r, _, _ in rows], 0.38, color=cols, alpha=0.45,
           hatch='////', edgecolor='white')
ax[1].set_yticks(ticks); ax[1].set_yticklabels(labels, fontsize=9)
for t, st in zip(ax[1].get_yticklabels(), styles):
    if st == 'header':
        t.set_fontstyle('italic'); t.set_color('#555555')
ax[1].tick_params(axis='y', length=0)
ax[1].set_ylim(ymax - 0.1, -0.6); ax[1].grid(axis='y', visible=False); ax[1].spines['left'].set_visible(False)
ax[1].set_xlabel('Share of each group whose route gains shade, 400 km (%)')
ax[1].legend([Patch(color='#777777'), Patch(facecolor='#777777', alpha=0.45, hatch='////', edgecolor='white')],
             ['All walkers (% of all walkers)', 'Walkers from high-vulnerability blocks (% of that group)'],
             fontsize=8.5, loc='upper center', bbox_to_anchor=(0.3, -0.16), ncol=1)
fig.text(0.01, 0.475, '(b) Who benefits: each bar is a percentage within its own group', fontsize=10.5, va='top')
fig.savefig(FIG / 'fig_targeting.pdf', bbox_inches='tight'); fig.savefig(REV / 'fig_targeting.png', dpi=160, bbox_inches='tight')
print('ok')
