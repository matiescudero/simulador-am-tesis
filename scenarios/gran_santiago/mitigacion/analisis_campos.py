# -*- coding: utf-8 -*-
"""Results of the heat-field sensitivity (protocolo_campos_calor.md): % averted heat burden on the TEST days by strategy
x budget under each field, overlap simulador_campo vs flujo, and the pre-registered criteria H1 and H2.
F0 (elevation, principal) is read from the main tree-planting evaluation. Writes resultados_campos.csv/.txt."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
A = D / 'arbolado'
C = A / 'campos'
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))


def gap(row):
    s = row.to_frame('b').assign(va=va.reindex(row.index)).sort_values('va')
    return s.b.tail(5).mean() / s.b.head(5).mean()


def summarise(R, campo):
    city = R.groupby(['escenario', 'fecha', 'semilla']).heat_load.sum().groupby('escenario').mean()
    com = R.groupby(['escenario', 'CUT', 'fecha', 'semilla']).heat_load.sum().groupby(['escenario', 'CUT']).mean().unstack()
    com = com / am_c.reindex(com.columns).values
    T = pd.DataFrame({'evitada_pct': 100 * (1 - city / city['base'])})
    T['brecha'] = [gap(com.loc[s]) for s in T.index]
    T = T.drop(index='base').reset_index()
    T['estrategia'] = [s.split('__')[0].rsplit('_', 1)[0] if s.startswith('aleatorio') else s.split('__')[0] for s in T.escenario]
    T['km'] = [int(s.split('__')[1]) for s in T.escenario]
    agg = T.groupby(['estrategia', 'km']).agg(evitada_pct=('evitada_pct', 'mean'), evitada_max=('evitada_pct', 'max'),
                                              brecha=('brecha', 'mean')).reset_index()
    agg.insert(0, 'campo', campo)
    agg.attrs['brecha_base'] = gap(com.loc['base'])
    return agg


rows, base_gaps = [], {}
R0 = pd.concat([pd.read_parquet(f) for f in glob.glob(str(A / 'evaluacion' / '*.parquet'))])
s0 = summarise(R0, 'F0_alt'); rows.append(s0); base_gaps['F0_alt'] = s0.attrs['brecha_base']
for F in ['F1_heatwatch', 'F2_altx3', 'F3_lst']:
    fs = glob.glob(str(C / F / 'evaluacion' / '*.parquet'))
    if not fs:
        continue
    R = pd.concat([pd.read_parquet(f) for f in fs])
    n = R.groupby('escenario')[['fecha', 'semilla']].apply(lambda x: len(x.drop_duplicates()))
    print(f'{F}: escenarios {len(n)}, corridas por escenario {sorted(set(n.values))} (deben ser 27)')
    s = summarise(R, F); rows.append(s); base_gaps[F] = s.attrs['brecha_base']
out = pd.concat(rows, ignore_index=True)

old = pd.read_parquet(A / 'seleccion.parquet')
lines = []
for F in out.campo.unique():
    t = out[(out.campo == F) & (out.km == 400)].set_index('estrategia')
    sim = 'simulador_campo' if 'simulador_campo' in t.index else 'simulador'
    if F == 'F0_alt':
        ov = 100 * len(set(old[(old.estrategia == 'simulador') & (old.presupuesto_km == 400)].calle) &
                       set(old[(old.estrategia == 'flujo') & (old.presupuesto_km == 400)].calle)) / \
             len(set(old[(old.estrategia == 'simulador') & (old.presupuesto_km == 400)].calle))
    else:
        new = pd.read_parquet(C / F / 'seleccion.parquet')
        a = set(new[new.presupuesto_km == 400].calle)
        ov = 100 * len(a & set(old[(old.estrategia == 'flujo') & (old.presupuesto_km == 400)].calle)) / len(a)
    ratio = t.loc[sim, 'evitada_pct'] / t.loc['flujo', 'evitada_pct']
    h1 = (ov < 80) and (ratio >= 1.10)
    rival = max(t.loc['estatico', 'evitada_pct'], t.loc['vulnerabilidad', 'evitada_pct'], t.loc['aleatorio', 'evitada_max'])
    h2 = t.loc['flujo', 'evitada_pct'] > rival
    lines.append(f'[{F}] 400 km | {sim} {t.loc[sim, "evitada_pct"]:.2f}% vs flujo {t.loc["flujo", "evitada_pct"]:.2f}% '
                 f'(razón {ratio:.3f}) | coincidencia {ov:.0f}% | H1 (el calor cambia la focalización): {"SÍ" if h1 else "NO"}')
    lines.append(f'[{F}] 400 km | flujo {t.loc["flujo", "evitada_pct"]:.2f}% vs mejor rival estático/vulnerabilidad/azar {rival:.2f}% '
                 f'| H2 (la movilidad gana): {"SÍ" if h2 else "NO"} | brecha base {base_gaps[F]:.3f}')
pd.set_option('display.width', 200)
txt = out.round(3).to_string(index=False) + '\n\n' + '\n'.join(lines)
print(txt)
out.to_csv(D / 'resultados_campos.csv', index=False)
(D / 'resultados_campos.txt').write_text(txt, encoding='utf-8')
