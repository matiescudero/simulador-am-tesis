# -*- coding: utf-8 -*-
"""Results of protocolo_sens_supuestos.md: baseline burden and comuna gap on the 15 heat-wave days for T05/T30/D05/D15
(vs the principal model: mitigacion/horario base runs), and tree targeting at 400 km on the test days for T05/T30
(vs mitigacion/resultados_arbolado.csv). Writes sens_supuestos_resultados.txt/.csv."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
P = ROOT / 'scenarios' / 'gran_santiago' / 'paper1'
MIT = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
AM, am_c = manz.n_edad_60_mas.sum(), manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
HEAT = sorted(pd.read_parquet(f).fecha.iloc[0] for f in glob.glob(str(MIT / 'horario' / 'base__*s5.parquet')))


def burden_gap(R):
    city = R.groupby(['fecha', 'semilla']).heat_load.sum().mean() / AM
    com = R.groupby(['CUT', 'fecha', 'semilla']).heat_load.sum().groupby('CUT').mean() / am_c
    s = com.to_frame('b').assign(va=va.reindex(com.index)).sort_values('va')
    return city, s.b.tail(5).mean() / s.b.head(5).mean()


rows = []
base0 = pd.concat([pd.read_parquet(f) for f in glob.glob(str(MIT / 'horario' / 'base__*.parquet'))])
c0, g0 = burden_gap(base0); rows.append(dict(variante='principal', carga=c0, brecha=g0))
S = pd.concat([pd.read_parquet(f) for f in glob.glob(str(P / 'sens_supuestos' / '*' / '*.parquet'))])
for v in ['T05', 'T30', 'D05', 'D15']:
    R = S[(S.variante == v) & (S.escenario == 'base') & S.fecha.isin(HEAT)]
    n = R[['fecha', 'semilla']].drop_duplicates().shape[0]
    c, g = burden_gap(R); rows.append(dict(variante=v, carga=c, brecha=g, corridas=n))
A = pd.DataFrame(rows); A['carga_vs_principal_%'] = 100 * (A.carga / c0 - 1)

arb = pd.read_csv(MIT / 'resultados_arbolado.csv')
tree = [dict(variante='principal', **{e: arb[(arb.estrategia == e) & (arb.km == 400)].evitada_pct.iloc[0]
                                      for e in ['simulador', 'flujo', 'estatico', 'vulnerabilidad']},
             aleatorio_1=np.nan)]
TEST = sorted(set(S[S.escenario == 'simulador__400'].fecha))
for v in ['T05', 'T30']:
    R = S[(S.variante == v) & S.fecha.isin(TEST)]
    city = R.groupby(['escenario', 'fecha', 'semilla']).heat_load.sum().groupby('escenario').mean()
    tree.append(dict(variante=v, **{s.split('__')[0]: 100 * (1 - city[s] / city['base']) for s in city.index if s != 'base'}))
T = pd.DataFrame(tree)
T['sim/flujo'] = T.simulador / T.flujo
T['flujo/mejor_rival'] = T.flujo / T[['estatico', 'vulnerabilidad', 'aleatorio_1']].max(axis=1)
lines = []
for _, r in A.iterrows():
    if r.variante != 'principal':
        lines.append(f"[{r.variante}] carga {r.carga:.1f} ({r['carga_vs_principal_%']:+.0f}%) | brecha {r.brecha:.2f} "
                     f"| criterio 1 (brecha en 1,31–1,87): {'SÍ' if 1.31 <= r.brecha <= 1.87 else 'NO'}")
for _, r in T.iterrows():
    if r.variante != 'principal':
        ok = 0.9 <= r['sim/flujo'] <= 1.1 and r['flujo/mejor_rival'] >= 3
        lines.append(f"[{r.variante}] 400 km: simulador {r.simulador:.2f}% flujo {r.flujo:.2f}% estático {r.estatico:.2f}% "
                     f"vulnerabilidad {r.vulnerabilidad:.2f}% azar {r.aleatorio_1:.2f}% | criterio 2: {'SÍ' if ok else 'NO'}")
pd.set_option('display.width', 200)
txt = A.round(3).to_string(index=False) + '\n\n' + T.round(3).to_string(index=False) + '\n\n' + '\n'.join(lines)
print(txt)
(P / 'sens_supuestos_resultados.txt').write_text(txt, encoding='utf-8')
A.to_csv(P / 'sens_supuestos_base.csv', index=False); T.to_csv(P / 'sens_supuestos_arbolado.csv', index=False)
