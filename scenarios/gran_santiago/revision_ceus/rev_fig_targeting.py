# -*- coding: utf-8 -*-
"""Main-text figure: heat burden averted by budget for every targeting rule (principal configuration, test days), with
(b) walkers gaining shade at 400 km. Colours as in fig_decision."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV = Path(__file__).resolve().parent
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,   # drawn at 7.0 in, printed at the 5.4 in text width 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})
T = pd.read_csv(REV / 'rev_resultados.csv')
P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none')].drop_duplicates(['rule', 'km'], keep='last')
small = pd.read_csv(REV / 'presupuesto_chico_resultados.csv')                    # 20-km budget (rev_presupuesto_chico.py)
P = pd.concat([P, small[['rule', '20']].rename(columns={'20': 'burden_averted_pct'}).assign(km=20)], ignore_index=True)
srb = P[(P.km == 400) & P.rule.str.startswith('SR_')].sort_values('burden_averted_pct').rule.iloc[-1]
RULES = [('flujo', 'Walking flow (no heat)', '#eb6834', 's', '--'), ('simulador_principal', 'Full exposure (flow + heat)', '#2a78d6', 'o', '-'),
         ('hyb_l3', 'Hybrid flow × vulnerability (λ=3)', '#4a3aa7', 'P', '-'),
         (srb, f'Best street-level residential ({srb.split("_")[1]}, {srb.split("_")[2]} m)', '#1baf7a', '^', '-'),
         ('estatico', 'Zone-level vulnerability–greenness index', '#eda100', 'D', '-.'), ('vulnerabilidad', 'Zone-level vulnerability', '#e87ba4', 'v', ':'),
         ('sin_arboles', 'Lowest canopy', '#008300', 'X', ':'), ('aleatorio_1', 'Random', '#9a9a9a', '.', '-')]
fig = plt.figure(figsize=(7.0, 7.0))
ax = [fig.add_axes([0.11, 0.645, 0.44, 0.32]), fig.add_axes([0.40, 0.11, 0.57, 0.38])]
for r, lab, col, mk, ls in RULES:
    g = P[P.rule == r].sort_values('km')
    ax[0].plot(g.km, g.burden_averted_pct, color=col, marker=mk, ls=ls, lw=1.8, ms=5, label=lab)
ax[0].set_xticks([20, 100, 200, 400]); ax[0].set_xlabel('Street length planted (km; canopy raised to 50%)')
ax[0].set_ylabel('Heat burden averted,\ntest days (%)'); ax[0].legend(fontsize=8.5, loc='upper left', bbox_to_anchor=(1.03, 1.0))
fig.text(0.01, 0.985, '(a) Exposure averted by targeting rule', fontsize=10.5, va='top')
g4 = P[P.km == 400].set_index('rule')
y = np.arange(len(RULES))
ax[1].barh(y + 0.2, [g4.loc[r, 'walkers_benefiting_pct'] for r, *_ in RULES], 0.38, color=[c for _, _, c, _, _ in RULES], label='All walkers (% of all walkers)')
ax[1].barh(y - 0.2, [g4.loc[r, 'highvuln_benefiting_pct'] for r, *_ in RULES], 0.38, color=[c for _, _, c, _, _ in RULES], alpha=0.45,
           hatch='////', edgecolor='white', label='Walkers from high-vulnerability blocks (% of that group)')
ax[1].set_yticks(y); ax[1].set_yticklabels([l.split(' (')[0] for _, l, *_ in RULES], fontsize=9); ax[1].invert_yaxis()
ax[1].set_xlabel('Share of each group whose route gains shade, 400 km (%)'); ax[1].grid(axis='y', visible=False)
from matplotlib.patches import Patch
ax[1].legend([Patch(color='#777777'), Patch(facecolor='#777777', alpha=0.45, hatch='////', edgecolor='white')],
              ['All walkers (% of all walkers)', 'Walkers from high-vulnerability blocks (% of that group)'],
              fontsize=8.5, loc='upper center', bbox_to_anchor=(0.3, -0.14), ncol=1)
fig.text(0.01, 0.515, '(b) Who benefits: each bar is a percentage within its own group', fontsize=10.5)
fig.savefig(FIG / 'fig_targeting.pdf', bbox_inches='tight'); fig.savefig(REV / 'fig_targeting.png', dpi=160, bbox_inches='tight')
print('ok')
