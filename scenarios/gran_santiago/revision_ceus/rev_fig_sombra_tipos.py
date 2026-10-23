# -*- coding: utf-8 -*-
"""Meeting figure (Spanish): heat burden averted over the years by trees (400 km, growing), shade sails (50 km, immediate)
and the bridge strategy, on streets prioritised by walking flow; reference: best static residential rule with full-grown trees."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'legend.frameon': False})
O = pd.read_csv(REV / 'sombra_tipos_resultados.csv')
T = pd.read_csv(REV / 'rev_resultados.csv')
P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none') & (T.km == 400)].drop_duplicates('rule', keep='last').set_index('rule')
txt = (REV / 'sombra_tipos_resultados.txt').read_text(encoding='utf-8')
trees = dict(zip([0, .25, .5, .75, 1], [float(x.split('→ ')[1]) for x in txt.splitlines()[1].split(': ')[1].split(', ')]))
bridge = dict(zip([0, .25, .5, .75, 1], [float(x.split('→ ')[1]) for x in txt.splitlines()[3].split(': ')[1].split(', ')]))
sail50 = O.toldos50.iloc[0]
years = np.arange(0, 31)
def curve(half):
    g = 1 / (1 + np.exp(-(years - half) / (half / 4))); return (g - g[0]) / (1 - g[0])
fig, ax = plt.subplots(figsize=(7.2, 4.2))
tr = {h: np.interp(curve(h), list(trees), list(trees.values())) for h in (6, 10, 15)}
br = {h: np.maximum(np.interp(curve(h), list(bridge), list(bridge.values())), tr[h]) for h in (6, 10, 15)}
ax.fill_between(years, tr[15], tr[6], color='#008300', alpha=0.15, lw=0)
ax.plot(years, tr[10], color='#008300', lw=2.2, label='Árboles, 400 km (crecen; banda: mitad de copa a 6–15 años)')
ax.fill_between(years, br[15], br[6], color='#4a3aa7', alpha=0.12, lw=0)
ax.plot(years, br[10], color='#4a3aa7', lw=2.2, label='Puente: toldos 50 km + árboles 400 km')
ax.axhline(sail50, color='#eb6834', lw=2.2, label='Toldos/velas, 50 km de mayor flujo (inmediato)')
ax.axhline(P.burden_averted_pct['SR_pop_250'], color='#777777', lw=1.2, ls='--')
ax.text(30, P.burden_averted_pct['SR_pop_250'] - 0.45, 'Mejor regla estática: 400 km de árboles ya crecidos', ha='right', fontsize=8.5, color='#555555')
ax.set_xlabel('Años desde la intervención'); ax.set_ylabel('Carga de calor evitada (%)')
ax.set_xlim(0, 30); ax.set_ylim(0, 11)
ax.legend(loc='upper left', fontsize=8.5)
ax.set_title('Todas las medidas en calles priorizadas por flujo de adultos mayores', fontsize=10.5, loc='left')
fig.savefig(REV / 'fig_sombra_tipos.png', dpi=170, bbox_inches='tight')
print('ok')
