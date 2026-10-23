# -*- coding: utf-8 -*-
"""CEUS revision figures from rev_resultados.csv (+ heat-field runs in mitigacion/resultados_campos.csv):
  Figure_decision: (a) burden averted at 400 km by rule, relative to the flow rule, under every robustness condition
                   (heat fields, exposure metrics, hot-day behaviour, alternative mobility); (b) efficiency vs distribution.
Colour = rule (fixed across panels); marker = family of robustness test."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV = Path(__file__).resolve().parent
MIT = REV.parent / 'mitigacion'
FIG = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\tex\paper1_ceus\figures')
plt.rcParams.update({'font.size': 10,   # drawn at 7.0 in, printed at the 5.4 in text width
                      'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})
INK, MUTED = '#222222', '#777777'
RULES = [('flujo', 'Walking flow (no heat)', '#eb6834'), ('simulador', 'Full exposure (flow + heat)', '#2a78d6'),
         ('hyb_l3', 'Hybrid: flow × vulnerability (λ=3)', '#4a3aa7'), ('SR_best', 'Best street-level residential', '#1baf7a'),
         ('estatico', 'Zone-level vulnerability–greenness index', '#eda100'), ('vulnerabilidad', 'Zone-level vulnerability', '#e87ba4'),
         ('sin_arboles', 'Lowest canopy', '#008300'), ('aleatorio', 'Random', '#9a9a9a')]
T = pd.read_csv(REV / 'rev_resultados.csv')
T['rule'] = T.rule.replace({'aleatorio_1': 'aleatorio'}).str.replace(r'^simulador_.*', 'simulador', regex=True)
t4 = T[T.km == 400].drop_duplicates(['mob', 'metric', 'behav', 'rule'], keep='last')

cond = []
for (mob, metric, behav), g in t4.groupby(['mob', 'metric', 'behav']):
    g = g.set_index('rule').burden_averted_pct
    sr = g[[r for r in g.index if str(r).startswith('SR_')]].max() if any(str(r).startswith('SR_') for r in g.index) else np.nan
    fam = 'Mobility model' if mob != 'M0' else ('Exposure metric' if metric != 'principal' else ('Hot-day behaviour' if behav != 'none' else 'Principal'))
    lab = {'Mroute': 'non-shortest routes', 'Mdest': 'stochastic destinations'}.get(mob, metric if metric != 'principal' else behav)
    row = {r: g.get(r, np.nan) for r, _, _ in RULES if r != 'SR_best'}; row['SR_best'] = sr
    if mob != 'M0' and 'flujoM0' in g.index:
        row['flujoM0'] = g['flujoM0']
    cond.append(dict(family=fam, label=lab, **row))
cf = pd.read_csv(MIT / 'resultados_campos.csv'); cf = cf[(cf.km == 400) & (cf.campo != 'F0_alt')]
for F, g in cf.groupby('campo'):
    g = g.set_index('estrategia').evitada_pct
    cond.append(dict(family='Heat field', label=F, flujo=g['flujo'], simulador=g['simulador_campo'], estatico=g['estatico'],
                     vulnerabilidad=g['vulnerabilidad'], sin_arboles=g['sin_arboles'], aleatorio=g['aleatorio']))
C = pd.DataFrame(cond)
C.to_csv(REV / 'rev_condiciones.csv', index=False)
FAM = {'Principal': ('*', 90), 'Heat field': ('s', 26), 'Exposure metric': ('D', 24), 'Hot-day behaviour': ('v', 26), 'Mobility model': ('o', 30)}

fig = plt.figure(figsize=(7.0, 7.6))
ax = [fig.add_axes([0.40, 0.605, 0.57, 0.35]), fig.add_axes([0.12, 0.07, 0.85, 0.39])]
for yi, (r, lab, col) in enumerate(RULES):
    for fi, (fam, (mk, sz)) in enumerate(FAM.items()):
        sub = C[C.family == fam]
        v = 100 * sub[r] / sub.flujo
        ax[0].scatter(v, np.full(len(v), yi) + (fi - 2) * 0.12, marker=mk, s=sz, color=col, edgecolor='white', linewidth=0.5,
                      zorder=3)
ax[0].set_yticks(range(len(RULES))); ax[0].set_yticklabels([r[1] for r in RULES]); ax[0].invert_yaxis()
ax[0].axvline(100, color=MUTED, lw=0.8, ls='--'); ax[0].set_xlim(0, 112)
ax[0].set_xlabel('Heat burden averted at 400 km, % of the walking-flow rule'); ax[0].grid(axis='y', visible=False)
fig.text(0.01, 0.985, f'(a) Decision robustness across {len(C)} conditions', fontsize=10.5, va='top')
from matplotlib.lines import Line2D
prox = [Line2D([], [], ls='', marker=mk, markersize=np.sqrt(sz), color='#555555', markeredgecolor='white') for mk, sz in FAM.values()]
ax[0].legend(prox, list(FAM), fontsize=8.5, loc='lower right', bbox_to_anchor=(0.9, 0.0), title='Test family', title_fontsize=9)

P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none')].drop_duplicates(['rule', 'km'], keep='last')
P['rule2'] = P.rule.where(~P.rule.str.startswith('SR_'), 'SR')
for km, sz in [(100, 14), (200, 26), (400, 44)]:
    s = P[P.km == km]
    for r, lab, col in RULES:
        rr = 'SR' if r == 'SR_best' else r
        q = s[s.rule2 == rr] if rr != 'hyb_l3' else s[s.rule.isin(['hyb_l1', 'hyb_l3', 'hyb_l10'])]
        ax[1].scatter(q.burden_averted_pct, q.gap, s=sz, color=col, edgecolor='white', linewidth=0.5, zorder=3, alpha=0.9 if km == 400 else 0.55)
hb = P[(P.km == 400) & P.rule.isin(['flujo', 'hyb_l1', 'hyb_l3', 'hyb_l10'])].set_index('rule').loc[['flujo', 'hyb_l1', 'hyb_l3', 'hyb_l10']]
ax[1].plot(hb.burden_averted_pct, hb.gap, color='#4a3aa7', lw=1, zorder=2)
for r, txt in [('flujo', 'λ=0'), ('hyb_l1', 'λ=1'), ('hyb_l3', 'λ=3'), ('hyb_l10', 'λ=10')]:
    ax[1].annotate(txt, (hb.loc[r, 'burden_averted_pct'], hb.loc[r, 'gap']), xytext=(4, 3), textcoords='offset points', fontsize=9, color=INK)
base_gap = P.gap_base.iloc[0]
ax[1].axhline(base_gap, color=MUTED, lw=0.8, ls='--'); ax[1].text(9.6, base_gap + 0.004, 'no planting', ha='right', fontsize=9, color=MUTED)
ax[1].set_xlabel('Heat burden averted (%)  →  efficiency'); ax[1].set_ylabel('Municipal disparity ratio after\nplanting (lower = less disparity)')
fig.text(0.01, 0.50, '(b) Efficiency vs distribution (100/200/400 km)', fontsize=10.5)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / 'fig_decision.pdf', bbox_inches='tight'); fig.savefig(REV / 'fig_decision.png', dpi=160, bbox_inches='tight')
print(C.round(2).to_string())
