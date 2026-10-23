# -*- coding: utf-8 -*-
"""Small budget (fixed 23-oct-2026 before running): 20 km of street (~2,000 street trees at ~1 tree per 10 m), the scale of
one corridor or one municipality (cf. the 20-km corridor of the regional 'Arbolado urbano' programme). Every rule keeps its
ranking from round 1 (length budget); M0, principal metric, test days, 3 seeds. Control: the same ranking code reproduces the
evaluated 400-km selections. Usage: python rev_presupuesto_chico.py (resumable)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'revision2'))
import numpy as np, pandas as pd
import rev_run, rev_common
from rev_common import ROOT, ARB, REV, MOBS, save, ok, exploded, build_deltas, run_pool, run_eval, eval_path, days, TEST, SEEDS, take

KM = 20
FP = REV / 'sel' / 'M0__km20.parquet'


def selections():
    import r2_budget
    zo = r2_budget.zone_orders()
    rows = [(r, KM, c) for r, o in zo.items() for c in take(o, KM)]
    T, R, ex = exploded('M0')
    w = pd.read_parquet(MOBS['M0'][0], columns=['agent_id', 'origin_node', 'dest_node', 'vuln_group'])
    ref = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet'); ref = ref[ref.km == 400]
    rev_run.ok = lambda *a, **k: False; rev_run.save = lambda *a, **k: None
    rev_run.BUDGETS = [400]
    chk = pd.concat([rev_run.mobility_rules('M0', ex, w), rev_run.simulator_rule('M0', 'principal', ex, w)])
    for r in ['flujo', 'hyb_l3', 'simulador_principal']:
        print(f'control {r}: 400 km idéntico al evaluado = {set(chk[chk.rule == r].calle) == set(ref[ref.rule == r].calle)}', flush=True)
    rev_run.BUDGETS = [KM]
    sel = pd.concat([pd.DataFrame(rows, columns=['rule', 'km', 'calle']), rev_run.static_rules().query("rule.str.startswith('SR_')", engine='python'),
                     rev_run.mobility_rules('M0', ex, w), rev_run.simulator_rule('M0', 'principal', ex, w)], ignore_index=True)
    save(sel, FP)
    build_deltas('M0', sel, R, ex)
    return sel


def table(sel):
    import glob
    scen = ['base'] + [f'{r}__{KM}' for r in sel.rule.unique()]
    fs = [f for f in glob.glob(str(REV / 'eval' / 'M0__principal__none' / '*.parquet')) if Path(f).stem.rsplit('__', 2)[0] in scen]
    D = pd.concat([pd.read_parquet(f).assign(scen=Path(f).stem.rsplit('__', 2)[0], k=Path(f).stem) for f in fs])
    city = D.groupby(['scen', 'k']).heat_load.sum().groupby('scen').mean()
    av = pd.Series({r: 100 * (1 - city[f'{r}__{KM}'] / city['base']) for r in sel.rule.unique()})
    T = pd.read_csv(REV / 'rev_resultados.csv')
    P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none')].drop_duplicates(['rule', 'km'], keep='last')
    P = P.pivot(index='rule', columns='km', values='burden_averted_pct')
    P[KM] = av
    P = P[[KM, 100, 200, 400]].sort_values(KM, ascending=False)
    P.to_csv(REV / 'presupuesto_chico_resultados.csv')
    srb = P.loc[[r for r in P.index if r.startswith('SR_')], KM].idxmax()
    rival = P.loc[[srb, 'estatico', 'vulnerabilidad', 'sin_arboles'], KM].max()
    lines = [f'Carga evitada (%) por regla y presupuesto (M0, principal, días de prueba):', P.round(2).to_string(),
             f'\n{KM} km: flujo {P.loc["flujo", KM]:.2f} | mejor residencial ({srb}) {P.loc[srb, KM]:.2f} | índice zonal {P.loc["estatico", KM]:.2f} | '
             f'flujo / mejor rival = {P.loc["flujo", KM] / rival:.1f}×']
    (REV / 'presupuesto_chico_resultados.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sel = pd.read_parquet(FP) if ok(FP) else selections()
    todo = [('M0', 'principal', 'none', f'{r}__{KM}', d, s) for r in sel.rule.unique() for d in days(TEST) for s in SEEDS
            if not ok(eval_path('M0', 'principal', 'none', f'{r}__{KM}', d, s), 'heat_load')]
    run_pool(run_eval, sorted(todo), f'{KM} km')
    table(sel)
