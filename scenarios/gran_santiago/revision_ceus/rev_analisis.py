# -*- coding: utf-8 -*-
"""CEUS revision — tidy results (protocolo_revision.md). One row per rule × budget × mobility × metric × behaviour:
burden_averted_pct, walkers_benefiting_pct, highvuln_benefiting_pct, gap (top-5/bottom-5 comunas), jaccard_vs_flow.
Includes the original tree-scenario runs (mitigacion/arbolado/evaluacion) for the principal configuration.
Writes rev_resultados.csv and rev_resumen.txt (criteria of the protocol)."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from rev_common import ROOT, MIT, ARB, REV, MOBS

manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
ORDER = va.sort_values().index


def gap(com):
    s = com.reindex(ORDER).dropna()
    return s.tail(5).mean() / s.head(5).mean()


def summarise(R, tag):
    city = R.groupby(['scen', 'fecha', 'semilla']).heat_load.sum().groupby('scen').mean()
    com = R.groupby(['scen', 'CUT', 'fecha', 'semilla']).heat_load.sum().groupby(['scen', 'CUT']).mean().unstack()
    com = com / am_c.reindex(com.columns).values
    rows = []
    for s in city.index:
        if s == 'base':
            continue
        rule, km = s.rsplit('__', 1)
        rows.append(dict(**tag, rule=rule, km=int(km), burden_averted_pct=100 * (1 - city[s] / city['base']), gap=gap(com.loc[s]),
                         gap_base=gap(com.loc['base'])))
    return rows


def load_eval(folder):
    out = []
    for f in glob.glob(str(folder / '*.parquet')):
        name = Path(f).stem; scen, fecha, seed = name.rsplit('__', 2)
        d = pd.read_parquet(f); d['scen'], d['fecha'], d['semilla'] = scen, fecha, seed
        out.append(d)
    return pd.concat(out) if out else None


rows = []
# original runs (principal configuration)
old = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ARB / 'evaluacion' / '*.parquet'))]).rename(columns={'escenario': 'scen'})
old['scen'] = old.scen.str.replace('simulador__', 'simulador_principal__')
rows += summarise(old, dict(mob='M0', metric='principal', behav='none', source='original'))
for folder in sorted((REV / 'eval').glob('*')):
    R = load_eval(folder)
    if R is None or 'base' not in set(R.scen):
        continue
    mob, metric, behav = folder.name.split('__')
    rows += summarise(R, dict(mob=mob, metric=metric, behav=behav, source='revision'))
T = pd.DataFrame(rows)
T = T[~((T.source == 'revision') & T.duplicated(['mob', 'metric', 'behav', 'rule', 'km'], keep='first') & False)]

# walkers benefiting and Jaccard vs flow, per mobility model
extra = []
for mob in T.mob.unique():
    w = pd.read_parquet(MOBS[mob][0], columns=['origin_node', 'dest_node', 'vuln_group'])
    sel = pd.concat([pd.read_parquet(f) for f in glob.glob(str(REV / 'sel' / f'{mob}__*.parquet'))]).drop_duplicates()
    for (rule, km), g in sel.groupby(['rule', 'km']):
        fp = REV / 'delta' / mob / f'{rule}__{km}.parquet'
        if not fp.exists():
            continue
        d = pd.read_parquet(fp); d = d[d.delta > 0.001]
        m = w.merge(d[['origin_node', 'dest_node']], on=['origin_node', 'dest_node'], how='left', indicator=True)
        ben = m._merge == 'both'
        f = set(sel[(sel.rule == 'flujo') & (sel.km == km)].calle); a = set(g.calle)
        extra.append(dict(mob=mob, rule=rule, km=km, walkers_benefiting_pct=100 * ben.mean(),
                          highvuln_benefiting_pct=100 * ben[m.vuln_group == 'alta'].mean(), jaccard_vs_flow=len(a & f) / len(a | f)))
X = pd.DataFrame(extra)
T = T.merge(X, on=['mob', 'rule', 'km'], how='left')
T = T.sort_values(['mob', 'metric', 'behav', 'km', 'burden_averted_pct'], ascending=[True, True, True, True, False])
T.to_csv(REV / 'rev_resultados.csv', index=False)

# ── protocol criteria ──
L = []
def best(sub, rules):
    s = sub[sub.rule.isin(rules)]
    return (s.burden_averted_pct.max(), s.loc[s.burden_averted_pct.idxmax(), 'rule']) if len(s) else (np.nan, '')
for (mob, metric, behav), sub in T[T.km == 400].groupby(['mob', 'metric', 'behav']):
    sub = sub.drop_duplicates('rule', keep='last').set_index('rule', drop=False)
    fl = sub.burden_averted_pct.get('flujo', np.nan)
    sim = sub[sub.rule.str.startswith('simulador')].burden_averted_pct.max()
    srb, srn = best(sub, [r for r in sub.rule if r.startswith('SR_')])
    stb, stn = best(sub, ['estatico', 'vulnerabilidad', 'sin_arboles', 'aleatorio', 'aleatorio_1'])
    line = f'[{mob} | {metric} | {behav}] 400 km: flujo {fl:.2f} | simulador {sim:.2f} | mejor SR {srb:.2f} ({srn}) | mejor estático {stb:.2f} ({stn})'
    if 'flujoM0' in sub.index:
        line += f" | flujoM0 {sub.burden_averted_pct['flujoM0']:.2f}"
    rivals = np.nanmax([srb, stb])
    line += f' | flujo / mejor rival = {fl / rivals:.2f} → criterio (≥ 2): {"SÍ" if fl / rivals >= 2 else "NO"}'
    L.append(line)
hy = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none') & (T.rule.isin(['flujo', 'hyb_l1', 'hyb_l3', 'hyb_l10', 'estatico', 'vulnerabilidad']))]
L.append('\nP1 híbrido (M0, principal):\n' + hy[['rule', 'km', 'burden_averted_pct', 'gap', 'highvuln_benefiting_pct', 'walkers_benefiting_pct', 'jaccard_vs_flow']]
         .drop_duplicates(['rule', 'km']).round(3).to_string(index=False))
pd.set_option('display.width', 250)
txt = '\n'.join(L)
print(txt)
(REV / 'rev_resumen.txt').write_text(txt, encoding='utf-8')
