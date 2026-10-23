# -*- coding: utf-8 -*-
"""Results of the tree-planting scenario on the TEST days: averted heat burden per older adult (total, per km planted),
by vulnerability group, change in the between-comuna gap; random strategy = mean (min–max) of 3 draws; plus the share of
walkers whose route gains shade. Writes resultados_arbolado.csv and a figure."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
A = D / 'arbolado'
R = pd.concat([pd.read_parquet(f) for f in glob.glob(str(A / 'evaluacion' / '*.parquet'))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
AM = manz.n_edad_60_mas.sum(); am_v = manz.groupby('vuln_group').n_edad_60_mas.sum(); am_c = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
nrun = R.groupby('escenario')[['fecha', 'semilla']].apply(lambda x: len(x.drop_duplicates()))
print('corridas por escenario (deben ser 27):', sorted(set(nrun.values)))

city = R.groupby(['escenario', 'fecha', 'semilla']).heat_load.sum().div(AM).groupby('escenario').mean()
vul = R.groupby(['escenario', 'vuln_group', 'fecha', 'semilla']).heat_load.sum().groupby(['escenario', 'vuln_group']).mean().unstack().div(am_v)
com = R.groupby(['escenario', 'CUT', 'fecha', 'semilla']).heat_load.sum().groupby(['escenario', 'CUT']).mean().unstack()
com = com / am_c.reindex(com.columns).values
def gap(row):
    s = row.to_frame('b').assign(va=va.reindex(row.index)).sort_values('va')
    return s.b.tail(5).mean() / s.b.head(5).mean()
w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet', columns=['origin_node', 'dest_node', 'vuln_group'])
rows = []
for s in city.index:
    r = dict(escenario=s, carga=city[s], evitada=city['base'] - city[s], evitada_pct=100 * (1 - city[s] / city['base']),
             brecha=gap(com.loc[s]))
    for g in ['alta', 'media', 'baja']:
        r[f'evitada_pct_{g}'] = 100 * (1 - vul.loc[s, g] / vul.loc['base', g])
    if s != 'base':
        dd = pd.read_parquet(A / 'delta_sombra' / f'{s}.parquet')
        r['% caminantes con más sombra'] = 100 * w.merge(dd[dd.delta > 0.001], on=['origin_node', 'dest_node']).shape[0] / len(w)
    rows.append(r)
T = pd.DataFrame(rows).set_index('escenario')
T['estrategia'] = [s.split('__')[0].rsplit('_', 1)[0] if s.startswith('aleatorio') else s.split('__')[0] for s in T.index]
T['km'] = [int(s.split('__')[1]) if '__' in s else 0 for s in T.index]
T['evitada_por_100km'] = np.where(T.km > 0, T.evitada / T.km * 100, np.nan)
agg = T[T.km > 0].groupby(['estrategia', 'km']).agg(
    evitada_pct=('evitada_pct', 'mean'), evitada_pct_min=('evitada_pct', 'min'), evitada_pct_max=('evitada_pct', 'max'),
    alta=('evitada_pct_alta', 'mean'), media=('evitada_pct_media', 'mean'), baja=('evitada_pct_baja', 'mean'),
    brecha=('brecha', 'mean'), caminantes_con_sombra=('% caminantes con más sombra', 'mean')).reset_index()
pd.set_option('display.width', 220)
print(f'base: carga {city["base"]:.2f} grados-min por adulto mayor; brecha {gap(com.loc["base"]):.3f}')
print(agg.round(3).to_string(index=False))
agg.to_csv(D / 'resultados_arbolado.csv', index=False)

names = {'simulador': 'Simulador (calles más usadas con calor)', 'flujo': 'Flujo peatonal de mayores (sin calor)', 'sin_arboles': 'Calles sin árboles', 'estatico': 'Índice estático clásico',
         'vulnerabilidad': 'Zonas más vulnerables', 'aleatorio': 'Al azar (3 sorteos)'}
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for e, g in agg.groupby('estrategia'):
    g = g.sort_values('km')
    ax[0].plot(g.km, g.evitada_pct, marker='o', label=names.get(e, e))
    if e == 'aleatorio':
        ax[0].fill_between(g.km, g.evitada_pct_min, g.evitada_pct_max, alpha=0.2)
ax[0].set_xlabel('km de calle arborizada (copa llevada a 50%)'); ax[0].set_ylabel('% de la carga de calor evitada')
ax[0].set_title('a) Carga evitada (días de prueba)'); ax[0].legend(fontsize=8)
g400 = agg[agg.km == 400].set_index('estrategia')[['alta', 'media', 'baja']]
g400.index = [names.get(i, i) for i in g400.index]
g400.plot.barh(ax=ax[1]); ax[1].set_xlabel('% evitado (400 km)'); ax[1].set_title('b) Por vulnerabilidad de la manzana (400 km)')
ax[1].legend(title='vulnerabilidad', fontsize=8)
plt.tight_layout(); fig.savefig(D / 'resultados_arbolado.png', dpi=130)
print('figura guardada')
