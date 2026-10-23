# -*- coding: utf-8 -*-
"""Revision round 2 — tidy outputs (protocolo_revision2.md):
  canopy_budget_sensitivity.csv      R2.1 street-length vs equal canopy-deficit budgets
  distribution_metric_sensitivity.csv R2.2 municipal disparity ratio + D_HL (high/low vulnerability blocks) + group reductions
  robustness_registry.csv            R2.4 one row per robustness condition
  route_detour_diagnostics.csv       R2.6 detour ratio of the perturbed-cost routes
Uses evaluation outputs of mitigacion/arbolado (principal, original rules) and revision_ceus/eval (all others)."""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'revision_ceus'))
import numpy as np, pandas as pd
from rev_common import ROOT, MIT, ARB, REV, MOBS
OUT = Path(__file__).resolve().parent
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c, am_v = manz.groupby('CUT').n_edad_60_mas.sum(), manz.groupby('vuln_group').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9)).sort_values()
S = pd.read_parquet(ARB / 'tramos_calle.parquet')
TOTAL = float((S[S.gap > 0].length * S[S.gap > 0].gap).sum() / 1000)
CODES = {75: 0.0075, 150: 0.015, 300: 0.030}


def load(folder, rename=None):
    out = []
    for f in glob.glob(str(folder / '*.parquet')):
        name = Path(f).stem; scen, fecha, seed = name.rsplit('__', 2)
        d = pd.read_parquet(f, columns=['CUT', 'vuln_group', 'heat_load']); d['scen'], d['fecha'], d['semilla'] = scen, fecha, seed
        out.append(d)
    return pd.concat(out)


def metrics(R):
    city = R.groupby(['scen', 'fecha', 'semilla']).heat_load.sum().groupby('scen').mean() / am_c.sum()
    grp = R.groupby(['scen', 'vuln_group', 'fecha', 'semilla']).heat_load.sum().groupby(['scen', 'vuln_group']).mean().unstack() / am_v
    com = (R.groupby(['scen', 'CUT', 'fecha', 'semilla']).heat_load.sum().groupby(['scen', 'CUT']).mean().unstack() / am_c).reindex(columns=va.index)
    rows = []
    for s in city.index:
        rule, km = ('base', 0) if s == 'base' else (s.rsplit('__', 1)[0], int(s.rsplit('__', 1)[1]))
        c = com.loc[s].dropna()
        rows.append(dict(scen=s, rule=rule, km=km, burden=city[s], municipal_disparity_ratio=c.tail(5).mean() / c.head(5).mean(),
                         D_HL=grp.loc[s, 'alta'] / grp.loc[s, 'baja'], **{f'burden_{g}': grp.loc[s, g] for g in ['baja', 'media', 'alta']}))
    T = pd.DataFrame(rows).set_index('scen')
    b = T.loc['base']
    T['burden_averted_pct'] = 100 * (1 - T.burden / b.burden)
    for g in ['baja', 'media', 'alta']:
        T[f'averted_pct_{g}'] = 100 * (1 - T[f'burden_{g}'] / b[f'burden_{g}'])
    return T.reset_index()


old = load(ARB / 'evaluacion'); old['scen'] = old.scen.str.replace('simulador__', 'simulador_principal__')
new = load(REV / 'eval' / 'M0__principal__none')
R = pd.concat([old, new[~new.scen.isin(set(old.scen))]])
T = metrics(R)
T['budget_type'] = np.where(T.km.isin(list(CODES)), 'equal_canopy_deficit', np.where(T.km > 0, 'street_length', 'none'))
T['budget_value'] = np.where(T.km.isin(list(CODES)), T.km.map(lambda k: CODES.get(k, np.nan) * 100), T.km)

# walkers benefiting + treatment effort
w = pd.read_parquet(MOBS['M0'][0], columns=['origin_node', 'dest_node', 'vuln_group'])
sel = pd.concat([pd.read_parquet(f) for f in glob.glob(str(REV / 'sel' / 'M0__*.parquet'))]).drop_duplicates()
eff = sel.merge(S[['calle', 'length', 'gap']], on='calle').assign(L=lambda d: d.length / 1000, C=lambda d: d.length * d.gap / 1000) \
         .groupby(['rule', 'km']).agg(street_km_treated=('L', 'sum'), canopy_deficit_km_added=('C', 'sum')).reset_index()
ben = []
for (rule, km), g in sel.groupby(['rule', 'km']):
    fp = REV / 'delta' / 'M0' / f'{rule}__{km}.parquet'
    if fp.exists():
        d = pd.read_parquet(fp); d = d[d.delta > 0.001]
        m = w.merge(d[['origin_node', 'dest_node']], on=['origin_node', 'dest_node'], how='left', indicator=True); b_ = m._merge == 'both'
        ben.append(dict(rule=rule, km=km, walkers_benefiting_pct=100 * b_.mean(), high_vulnerability_walkers_benefiting_pct=100 * b_[m.vuln_group == 'alta'].mean()))
T = T.merge(eff, on=['rule', 'km'], how='left').merge(pd.DataFrame(ben), on=['rule', 'km'], how='left')
cols = ['budget_type', 'budget_value', 'rule', 'street_km_treated', 'canopy_deficit_km_added', 'burden_averted_pct', 'walkers_benefiting_pct',
        'high_vulnerability_walkers_benefiting_pct', 'municipal_disparity_ratio', 'D_HL', 'averted_pct_baja', 'averted_pct_media', 'averted_pct_alta']
T = T[T.rule != 'base'].sort_values(['budget_type', 'budget_value', 'burden_averted_pct'], ascending=[True, True, False])
base = metrics(R[R.scen == 'base']).iloc[0]
T[cols].to_csv(OUT / 'canopy_budget_sensitivity.csv', index=False)
T[cols].to_csv(OUT / 'distribution_metric_sensitivity.csv', index=False)

# ── R2.4 registry ──
co = pd.read_csv(REV / 'rev_condiciones.csv')
reg = []
for i, r in co.iterrows():
    fam = r.family; lab = r.label
    reg.append(dict(condition_id=i + 1, family=fam, label=lab, principal_or_sensitivity='principal' if fam == 'Principal' else 'sensitivity',
                    heat_field=lab if fam == 'Heat field' else 'elevation', exposure_metric=lab if fam == 'Exposure metric' else 'NIOSH-3',
                    hot_day_behavior=lab if fam == 'Hot-day behaviour' else 'none', mobility_model=lab if fam == 'Mobility model' else 'principal'))
reg = pd.DataFrame(reg); reg.to_csv(OUT / 'robustness_registry.csv', index=False)

# ── R2.6 detour ratio ──
def routes(folder):
    return pd.concat([pd.read_parquet(f, columns=['origin_node', 'dest_node', 'route_length_m']) for f in glob.glob(str(folder / 'bloque_*.parquet'))])
rr = routes(MOBS['M0'][1]).merge(routes(MOBS['Mroute'][1]), on=['origin_node', 'dest_node'], suffixes=('_sp', '_pert'))
rr = rr[rr.route_length_m_sp > 0]; ratio = rr.route_length_m_pert / rr.route_length_m_sp
det = pd.DataFrame([dict(sigma=0.3, source='heuristic (round 1); not calibrated or literature-based', n_pairs=len(rr),
                         share_identical=(np.abs(ratio - 1) < 1e-6).mean(), mean=ratio.mean(), median=ratio.median(),
                         p90=ratio.quantile(.9), p95=ratio.quantile(.95), p99=ratio.quantile(.99), max=ratio.max())])
det.to_csv(OUT / 'route_detour_diagnostics.csv', index=False)

pd.set_option('display.width', 250)
show = ['flujo', 'simulador_principal', 'hyb_l1', 'hyb_l3', 'hyb_l10', 'SR_pop_250', 'SR_heat_250', 'SR_pop_100', 'estatico', 'vulnerabilidad', 'sin_arboles', 'aleatorio_1']
txt = [f'base: municipal disparity {base.municipal_disparity_ratio:.3f} | D_HL {base.D_HL:.3f}']
for bt, bv in [('street_length', 400), ('equal_canopy_deficit', 3.0), ('street_length', 100), ('equal_canopy_deficit', 0.75)]:
    t = T[(T.budget_type == bt) & np.isclose(T.budget_value, bv) & T.rule.isin(show)]
    txt.append(f'\n== {bt} {bv} ==\n' + t[cols[2:]].round(3).to_string(index=False))
txt.append('\nregistry:\n' + reg.to_string(index=False)); txt.append('\ndetour:\n' + det.round(3).to_string(index=False))
txt = '\n'.join(txt); print(txt); (OUT / 'r2_resultados.txt').write_text(txt, encoding='utf-8')
