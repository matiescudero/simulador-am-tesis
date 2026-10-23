# -*- coding: utf-8 -*-
"""Results of the timing-advisory scenario: reduction of the heat burden per older adult (city, vulnerability groups,
comunas) relative to the base, averaged over the 15 real heat-wave days and 3 seeds."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
D = ROOT / 'scenarios' / 'gran_santiago' / 'mitigacion'
R = pd.concat([pd.read_parquet(f) for f in glob.glob(str(D / 'horario' / '*.parquet'))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
AM = manz.n_edad_60_mas.sum()
am_v = manz.groupby('vuln_group').n_edad_60_mas.sum()
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
print('días × semillas por variante:', R.groupby('variante')[['fecha', 'semilla']].apply(lambda x: len(x.drop_duplicates())).to_dict())

city = R.groupby(['variante', 'fecha', 'semilla']).heat_load.sum().div(AM).groupby('variante').mean()
vul = R.groupby(['variante', 'vuln_group', 'fecha', 'semilla']).heat_load.sum().groupby(['variante', 'vuln_group']).mean().unstack().div(am_v)
com = R.groupby(['variante', 'CUT', 'fecha', 'semilla']).heat_load.sum().groupby(['variante', 'CUT']).mean().unstack().div(am_c.reindex(R.CUT.unique()).sort_index())
out = pd.DataFrame({'carga_ciudad': city, 'reduccion_%': 100 * (1 - city / city['base'])})
for g in ['alta', 'media', 'baja']:
    out[f'red_%_vuln_{g}'] = 100 * (1 - vul[g] / vul.loc['base', g])
def gap(row):
    s = row.to_frame('b').assign(va=va.reindex(row.index)).sort_values('va')
    return s.b.tail(5).mean() / s.b.head(5).mean()
out['brecha_top5_bottom5'] = com.apply(gap, axis=1)
out['r_carga_vuln'] = com.apply(lambda r: np.corrcoef(r, va.reindex(r.index))[0, 1], axis=1)
order = ['base', 'manana_25', 'manana_50', 'manana_100', 'tarde_50', 'mixto_50']
pd.set_option('display.width', 200)
print(out.loc[order].round(2).to_string())
out.loc[order].to_csv(D / 'resultados_horario.csv')
