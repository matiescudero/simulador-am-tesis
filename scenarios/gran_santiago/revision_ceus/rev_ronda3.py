# -*- coding: utf-8 -*-
"""CEUS revision, round 3 — sensitivity analyses requested by the advisor (protocolo_ronda3.md). All at 400 km, M0,
test days × 3 seeds. They are post-hoc and kept apart from the 12 pre-specified robustness conditions:
  A  ramp     two-hour linear ramp at each end of the afternoon lapse rate (full-exposure rule re-derived)
  B  t30/t70  canopy target of 30% and 70% instead of 50% (candidates, rankings and added shade all change)
  C  v2       vulnerability index without the share aged 60+ and foot commuting (rules and outcome measures that use
              the index are rebuilt; the mobility layer is not regenerated)
Selections: ronda3/sel.parquet. Deltas: delta/M0/{scen}.parquet (prefixed names). Evaluation: ronda3/eval/{metric}/.
Usage: python rev_ronda3.py (resumable; writes ronda3/ronda3_resultados.csv, ronda3_extra.csv, ronda3_distribucion.csv and ronda3_resumen.txt)."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

from rev_common import ROOT, ARB, REV, MOBS, save, ok, exploded, take, run_pool, run_train, train_path, simulate, days, TRAIN, TEST, SEEDS

R3 = REV / 'ronda3'
KM = 400
TARGETS = {'t30': 0.3, 't70': 0.7}
CORE = ['estatico', 'vulnerabilidad', 'sin_arboles', 'aleatorio_1', 'SR_pop_250', 'SR_heat_250']
RULES_B = ['flujo', 'simulador_principal', 'SR_pop_250', 'estatico', 'vulnerabilidad', 'sin_arboles', 'aleatorio_1']
RULES_C = ['estatico', 'vulnerabilidad', 'SR_vuln_250', 'SR_heat_250', 'hyb_l3']
RIVALS = ('SR_', 'aleatorio', 'estatico', 'vulnerabilidad', 'sin_arboles')
z = lambda s: (s - s.mean()) / s.std()


# ── blocks and vulnerability indices ──
def blocks():
    """Block table with the original index/terciles (idx, grp) and the alternative ones (idx2, grp2)."""
    b = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet',
                        columns=['MANZENT', 'n_per', 'n_edad_60_mas', 'indice_vulnerabilidad', 'vuln_group', 'ndvi_norm', 'x_rep', 'y_rep'])
    c = pd.read_parquet(ROOT / 'data/processed/manzanas_gran_santiago_paper.parquet',
                        columns=['MANZENT', 'pct_60mas', 'pct_discapacidad', 'pct_analfabet', 'pct_hacinamiento', 'pct_allegados',
                                 'pct_camina', 'pct_terciaria'])
    assert (b.MANZENT.values == c.MANZENT.values).all(), 'las tablas de manzanas no están en el mismo orden'
    zs = lambda cols: np.column_stack([(c[k] - c[k].mean()) / c[k].std(ddof=0) for k in cols])     # StandardScaler
    full = np.c_[zs(['pct_60mas', 'pct_discapacidad', 'pct_analfabet', 'pct_hacinamiento', 'pct_allegados', 'pct_camina']), -zs(['pct_terciaria'])]
    alt = np.c_[zs(['pct_discapacidad', 'pct_analfabet', 'pct_hacinamiento', 'pct_allegados']), -zs(['pct_terciaria'])]
    grp = lambda v: pd.qcut(v, q=3, labels=['baja', 'media', 'alta']).astype(str)
    b = b.rename(columns={'indice_vulnerabilidad': 'idx', 'vuln_group': 'grp'})
    b['idx2'] = alt.mean(axis=1); b['grp2'] = np.asarray(grp(pd.Series(b.idx2.values)))
    rep_idx = np.allclose(full.mean(axis=1), b.idx.values, atol=1e-9)
    rep_grp = (np.asarray(grp(pd.Series(full.mean(axis=1)))) == b.grp.values).all()
    print(f'control índice: reproduce el índice original = {rep_idx}; los terciles originales = {rep_grp}', flush=True)
    assert rep_idx and rep_grp, 'no se reproduce el índice original a partir de sus componentes'
    return b


# ── rankings (same logic as arb_seleccion.py / rev_run.py, with the street table and block table as arguments) ──
def zone_orders(cand, mb, idx, grp):
    m = mb[mb.n_per > 0].copy()
    m['E1'] = z(1 - m.ndvi_norm) + z(m.n_edad_60_mas / m.n_per) + z(m[idx])
    m['ZONA'] = m.MANZENT.astype('int64') // 1000
    zon = m.groupby('ZONA').apply(lambda g: pd.Series({'E1': np.average(g.E1, weights=g.n_edad_60_mas + 1e-9),
                                                       'pvuln': np.average(g[grp] == 'alta', weights=g.n_edad_60_mas + 1e-9)}))
    c = cand.copy().merge(zon, left_on='ZONA', right_index=True, how='left')
    return {'aleatorio_1': c.sample(frac=1, random_state=100),
            'estatico': c.sort_values(['E1', 'gap'], ascending=[False, False]),
            'vulnerabilidad': c.sort_values(['pvuln', 'gap'], ascending=[False, False]),
            'sin_arboles': c.sample(frac=1, random_state=7).sort_values('gap', ascending=False, kind='stable')}


def residential_orders(cand, mb, idx):
    import rasterio
    m = mb[mb.n_edad_60_mas > 0].reset_index(drop=True)
    vpct = m[idx].rank(pct=True).values
    with rasterio.open(ROOT / 'data/raw/lst_gran_santiago.tif') as src:
        lst = np.array([v[0] for v in src.sample(zip(cand.x, cand.y))], float)
    lst[~np.isfinite(lst) | (lst < -50)] = np.nan
    hpct = pd.Series(lst, index=cand.index).fillna(np.nanmedian(lst)).rank(pct=True).values
    nb = cKDTree(np.c_[m.x_rep, m.y_rep]).query_ball_point(np.c_[cand.x, cand.y], r=250)
    n60 = m.n_edad_60_mas.values
    pop = np.array([n60[i].sum() for i in nb], float)
    vw = np.array([np.average(vpct[i], weights=n60[i]) if len(i) else 0.0 for i in nb])
    sc = {'SR_pop_250': pop * cand.gap.values, 'SR_vuln_250': pop * vw * cand.gap.values, 'SR_heat_250': pop * vw * hpct * cand.gap.values}
    return {k: cand.assign(score=v).sort_values('score', ascending=False) for k, v in sc.items()}


def mobility_orders(cand, ex, w, grp):
    pw = w.assign(high=(w[grp] == 'alta').astype(float)).groupby(['origin_node', 'dest_node']).agg(n=('agent_id', 'size'), h=('high', 'sum')).reset_index()
    e = ex[['origin_node', 'dest_node', 'calle']].drop_duplicates().merge(pw, on=['origin_node', 'dest_node'])
    out = {}
    for name, lam in [('flujo', 0), ('hyb_l3', 3)]:
        f = (e.n + lam * e.h).groupby(e.calle).sum()
        out[name] = cand.assign(score=cand.calle.map(f).fillna(0) * cand.gap).sort_values('score', ascending=False)
    return out


def simulator_order(cand, ex, w, files):
    assert len(files) == 18, f'entrenamiento incompleto: {len(files)}'
    H = pd.concat([pd.read_parquet(f) for f in files]).groupby('agent_id').heat_load.mean()
    ph = w.assign(heat=w.agent_id.map(H).fillna(0)).groupby(['origin_node', 'dest_node']).heat.sum().reset_index()
    e = ex.merge(ph, on=['origin_node', 'dest_node']); e = e[e.heat > 0]
    expo = (e.heat * e.len / e.route_length_m).groupby(e.calle).sum()
    return cand.assign(score=cand.calle.map(expo).fillna(0) / cand.length * cand.gap).sort_values('score', ascending=False)


def all_orders(cand, ex, w, mb, idx, grp, train_files):
    o = {**zone_orders(cand, mb, idx, grp), **residential_orders(cand, mb, idx), **mobility_orders(cand, ex, w, grp)}
    o['simulador_principal'] = simulator_order(cand, ex, w, train_files)
    return o


def build_delta(scen, calles, target, R, ex):
    fp = REV / 'delta' / 'M0' / f'{scen}.parquet'
    if fp.exists():
        return
    rl = R.set_index(['origin_node', 'dest_node']).route_length_m
    sub = ex[ex.calle.isin(set(calles))]
    d = (sub.len * (np.maximum(sub.can, target) - sub.can)).groupby([sub.origin_node, sub.dest_node]).sum()
    save((d / rl.reindex(d.index)).rename('delta').reset_index(), fp)


def selections():
    fp = R3 / 'sel.parquet'
    if ok(fp):
        return pd.read_parquet(fp)
    T, R, ex = exploded('M0')
    mb = blocks()
    w = pd.read_parquet(MOBS['M0'][0], columns=['agent_id', 'origin_node', 'dest_node', 'vuln_group', 'MANZENT'])
    w['grp'] = w.vuln_group; w['grp2'] = w.MANZENT.map(dict(zip(mb.MANZENT, mb.grp2)))
    S = pd.read_parquet(ARB / 'tramos_calle.parquet')
    tr0 = glob.glob(str(ARB / 'entrenamiento' / '*.parquet'))
    rows = []
    # control: the re-implemented rankings reproduce the evaluated 400-km selections (target 50%, original index)
    ref = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet'); ref = ref[ref.km == KM]
    o0 = all_orders(S[S.gap > 0], ex, w, mb, 'idx', 'grp', tr0)
    for r, o in o0.items():
        same = set(take(o, KM)) == set(ref[ref.rule == r].calle)
        print(f'control {r}: selección de {KM} km idéntica a la evaluada = {same}', flush=True)
        assert same, f'{r}: el ranking re-implementado no reproduce la selección original'
    # A: full-exposure rule re-derived under the ramp
    oA = simulator_order(S[S.gap > 0], ex, w, glob.glob(str(REV / 'train' / 'M0__ramp' / '*.parquet')))
    rows += [('simulador_ramp', 0.5, c) for c in take(oA, KM)]
    # B: canopy targets
    for tag, tau in TARGETS.items():
        cand = S.assign(gap=np.clip(tau - S.canopy, 0, None)); cand = cand[cand.gap > 0]
        oB = all_orders(cand, ex, w, mb, 'idx', 'grp', tr0)
        rows += [(f'{tag}_{r}', tau, c) for r in RULES_B for c in take(oB[r], KM)]
    # C: alternative vulnerability index
    oC = all_orders(S[S.gap > 0], ex, w, mb, 'idx2', 'grp2', tr0)
    rows += [(f'v2_{r}', 0.5, c) for r in RULES_C for c in take(oC[r], KM)]
    sel = pd.DataFrame(rows, columns=['rule', 'target', 'calle'])
    for (rule, tau), g in sel.groupby(['rule', 'target']):
        build_delta(f'{rule}__{KM}', g.calle, tau, R, ex)
    save(sel, fp)
    return sel


# ── evaluation ──
def eval3_path(metric, scen, date, seed):
    return R3 / 'eval' / metric / f'{scen}__{date}__s{seed}.parquet'


def run_eval3(t):
    fp = eval3_path(*t)
    if ok(fp, 'heat_load'):
        return t, 'ya existía'
    metric, scen, date, seed = t
    day = simulate('M0', metric, 'none', scen, date, seed)
    g = day.groupby(['CUT', 'vuln_group']).heat_load.agg(['sum', 'size']).reset_index().rename(columns={'sum': 'heat_load', 'size': 'n'})
    save(g, fp)
    return t, 'ok'


def load(files):
    out = []
    for f in files:
        scen, fecha, seed = Path(f).stem.rsplit('__', 2)
        out.append(pd.read_parquet(f, columns=['CUT', 'heat_load']).assign(scen=scen, fecha=fecha, semilla=seed))
    return pd.concat(out)


def averted(D):
    city = D.groupby(['scen', 'fecha', 'semilla']).heat_load.sum().groupby('scen').mean()
    return (100 * (1 - city.drop('base') / city['base'])), city['base']


def block(title, av, strip=''):
    av = av.rename(lambda s: s.replace(f'__{KM}', '').replace(strip, '')).sort_values(ascending=False)
    riv = av[[r for r in av.index if r.startswith(RIVALS)]]
    sim = av[[r for r in av.index if r.startswith('simulador')]]
    L = [title, av.round(2).to_string()]
    if 'flujo' in av and len(riv):
        L.append(f'flujo / mejor rival ({riv.idxmax()}) = {av["flujo"] / riv.max():.2f}×' +
                 (f' | exposición completa = {100 * sim.iloc[0] / av["flujo"]:.1f}% de flujo' if len(sim) else ''))
    return L, av


def analysis(sel):
    mb = blocks()
    rows, L, X = [], [], {}
    # principal runs: the round-1 rules live in mitigacion/arbolado/evaluacion (named simulador__km), the rest in eval/
    want = ['base'] + [f'{r}__{KM}' for r in set(RULES_B + RULES_C + CORE + ['SR_vuln_250', 'hyb_l3'])]
    pick = lambda folder, ren={}: [f for f in glob.glob(str(folder / '*.parquet')) if ren.get(Path(f).stem.rsplit('__', 2)[0], Path(f).stem.rsplit('__', 2)[0]) in want]
    P = load(pick(REV / 'eval' / 'M0__principal__none'))
    O = load(pick(ARB / 'evaluacion', {f'simulador__{KM}': f'simulador_principal__{KM}'}))
    O['scen'] = O.scen.replace({f'simulador__{KM}': f'simulador_principal__{KM}'})
    P = pd.concat([P, O[~O.scen.isin(set(P.scen))]])
    av0, base0 = averted(P)
    l, a = block('── Principal (escalón, meta 50%, índice original) ──', av0); L += l + ['']
    rows += [dict(analysis='principal', rule=r, averted_pct=v) for r, v in a.items()]
    # A
    A = load(glob.glob(str(R3 / 'eval' / 'ramp' / '*.parquet')))
    avA, baseA = averted(A)
    l, a = block(f'── A. Rampa de dos horas (carga base {100 * (baseA / base0 - 1):+.2f}% respecto del escalón) ──', avA); L += l + ['']
    rows += [dict(analysis='ramp', rule=r, averted_pct=v) for r, v in a.items()]
    f0 = set(pd.read_parquet(REV / 'sel' / 'M0__principal.parquet').query("rule == 'simulador_principal' and km == @KM").calle)
    fA = set(sel[sel.rule == 'simulador_ramp'].calle)
    L += [f'calles de exposición completa (rampa) vs (escalón): Jaccard {len(f0 & fA) / len(f0 | fA):.3f}', '']
    cb = lambda D: D[D.scen == 'base'].groupby('CUT').heat_load.sum()
    dc = 100 * (cb(A) / cb(P) - 1)                                   # the ramp shifts burden between high and low municipalities
    L += [f'cambio de la carga base por comuna con la rampa: de {dc.min():+.1f}% a {dc.max():+.1f}%', '']
    X.update(ramp_base_change_pct=100 * (baseA / base0 - 1), ramp_jaccard_sim=len(f0 & fA) / len(f0 | fA),
             ramp_cut_change_min=dc.min(), ramp_cut_change_max=dc.max())
    # B
    S = pd.read_parquet(ARB / 'tramos_calle.parquet')
    L.append('Red con copa ≥ meta (% del largo): ' + ', '.join(f'{int(100 * t)}%: {100 * S.length[S.canopy >= t].sum() / S.length.sum():.1f}' for t in (0.3, 0.5, 0.7)))
    X.update({f'net_share_canopy_ge_{int(100 * t)}': 100 * S.length[S.canopy >= t].sum() / S.length.sum() for t in (0.3, 0.5, 0.7)})
    E = load(glob.glob(str(R3 / 'eval' / 'principal' / '*.parquet')))
    E = pd.concat([E, P[P.scen == 'base']])
    for tag, tau in TARGETS.items():
        avB, _ = averted(E[E.scen.str.startswith(tag) | (E.scen == 'base')])
        l, a = block(f'── B. Meta de copa {int(100 * tau)}% ──', avB, strip=f'{tag}_'); L += l + ['']
        rows += [dict(analysis=tag, rule=r, averted_pct=v) for r, v in a.items()]
    # C
    chg = mb.grp != mb.grp2
    L += ['── C. Índice de vulnerabilidad sin 60+ ni caminata al trabajo ──',
          f'manzanas que cambian de tercil: {100 * chg.mean():.1f}% | personas 60+ en esas manzanas: {100 * mb.n_edad_60_mas[chg].sum() / mb.n_edad_60_mas.sum():.1f}% | '
          f'Spearman entre índices: {mb.idx.corr(mb.idx2, method="spearman"):.2f}',
          'tercil original (filas) vs alternativo (columnas), % de manzanas:',
          (100 * pd.crosstab(mb.grp, mb.grp2, normalize='all')).round(1).to_string()]
    X.update(v2_blocks_changed_pct=100 * chg.mean(), v2_older_changed_pct=100 * mb.n_edad_60_mas[chg].sum() / mb.n_edad_60_mas.sum(),
             v2_spearman=mb.idx.corr(mb.idx2, method='spearman'))
    avC, _ = averted(E[E.scen.str.startswith('v2_') | (E.scen == 'base')])
    keep = av0[[f'{r}__{KM}' for r in ['flujo', 'simulador_principal', 'SR_pop_250', 'sin_arboles', 'aleatorio_1']]]
    l, a = block('reglas con el índice alternativo (flujo, exposición completa, SR_pop y referencias no usan el índice):', pd.concat([avC, keep]), strip='v2_'); L += l
    rows += [dict(analysis='v2', rule=r, averted_pct=v) for r, v in a.items()]
    # disparity ratio and high-vulnerability walkers benefiting, with the alternative terciles
    mb['CUT'] = (mb.MANZENT.astype('int64') // 10**9).astype(int)
    am_c = mb.groupby('CUT').n_edad_60_mas.sum()
    w = pd.read_parquet(MOBS['M0'][0], columns=['origin_node', 'dest_node', 'MANZENT'])
    w['grp'] = w.MANZENT.map(dict(zip(mb.MANZENT, mb.grp))); w['grp2'] = w.MANZENT.map(dict(zip(mb.MANZENT, mb.grp2)))
    allD = pd.concat([P, E[E.scen.str.startswith('v2_')]])
    com = allD.groupby(['scen', 'CUT', 'fecha', 'semilla']).heat_load.sum().groupby(['scen', 'CUT']).mean().unstack()
    com = com / am_c.reindex(com.columns).values
    T = []
    for g in ['grp', 'grp2']:
        order = mb.groupby('CUT').apply(lambda d: np.average(d[g] == 'alta', weights=d.n_edad_60_mas + 1e-9)).sort_values().index
        gap = lambda s: s.reindex(order).dropna().tail(5).mean() / s.reindex(order).dropna().head(5).mean()
        for scen in ['base', f'flujo__{KM}', f'hyb_l3__{KM}', f'v2_hyb_l3__{KM}', f'estatico__{KM}', f'v2_estatico__{KM}', f'vulnerabilidad__{KM}', f'v2_vulnerabilidad__{KM}']:
            hv = np.nan
            if scen != 'base':
                d = pd.read_parquet(REV / 'delta' / 'M0' / f'{scen}.parquet'); d = d[d.delta > 0.001]
                ben = w.merge(d[['origin_node', 'dest_node']], on=['origin_node', 'dest_node'], how='left', indicator=True)._merge == 'both'
                hv = 100 * ben[(w[g] == 'alta').values].mean()
            T.append(dict(terciles='original' if g == 'grp' else 'alternativo', scen=scen.replace(f'__{KM}', ''), disparity_ratio=gap(com.loc[scen]),
                          averted_pct=np.nan if scen == 'base' else (avC.get(scen, av0.get(scen, np.nan))), highvuln_benefiting_pct=hv))
    T = pd.DataFrame(T)
    L += ['', 'razón de disparidad municipal y % de caminantes de alta vulnerabilidad que ganan sombra, según los terciles usados para medir:',
          T.round(3).to_string(index=False), '']
    T.to_csv(R3 / 'ronda3_distribucion.csv', index=False)
    pd.DataFrame(rows).to_csv(R3 / 'ronda3_resultados.csv', index=False)
    pd.Series(X, name='value').rename_axis('key').to_csv(R3 / 'ronda3_extra.csv')
    (R3 / 'ronda3_resumen.txt').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    R3.mkdir(exist_ok=True)
    for tmp in R3.rglob('*.tmp'):
        tmp.unlink()
    run_pool(run_train, sorted(('M0', 'ramp', d, s) for d in days(TRAIN) for s in SEEDS if not ok(train_path('M0', 'ramp', d, s), 'heat_load')),
             'A entrenamiento rampa')
    sel = selections()
    scA = ['base', 'flujo__400', 'simulador_ramp__400'] + [f'{r}__400' for r in CORE]
    scBC = [f'{r}__{KM}' for r in sel.rule.unique() if r != 'simulador_ramp']
    todo = [(m, sc, d, s) for m, scs in [('ramp', scA), ('principal', scBC)] for sc in scs for d in days(TEST) for s in SEEDS
            if not ok(eval3_path(m, sc, d, s), 'heat_load')]
    run_pool(run_eval3, sorted(todo), 'ronda 3')
    analysis(sel)
    print('LISTO ronda 3', flush=True)
