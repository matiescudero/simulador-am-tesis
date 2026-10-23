# -*- coding: utf-8 -*-
"""Type of shade over time (fixed 22-oct-2026 before running). Same targeting logic (walking-flow ranking), M0, principal
metric, test days, 3 seeds.
  Trees   400 km of flow streets; canopy at a fraction g of its growth towards 50% (g = 0.25, 0.5, 0.75; g = 1 is flujo__400).
  Built   shade sails/awnings on the 25, 50, 100 km of highest flow; shade fraction raised to 0.8 from day one
          (ASSUMPTION: structures cover the sidewalk but not every metre of the segment).
  Bridge  sails on the top 50 km while the 400 km of trees grow (shade = max(sail, tree) there; g = 1 added after a first run
          showed the curve needs it).
Tree growth over years is applied afterwards as an assumption (logistic; half of the canopy at 6, 10 or 15 years), since the
literature only indicates 15–30 years for substantial shade. No costs are used. Usage: python rev_sombra_tipos.py (resumable)."""
import numpy as np, pandas as pd
from rev_common import *

SAIL = 0.8
GROW = [0.25, 0.5, 0.75]
SAIL_KM = [25, 50, 100]
TAG = 'st'                                # scenario prefix


def flow_order(ex):
    S = pd.read_parquet(ARB / 'tramos_calle.parquet'); cand = S[S.gap > 0].reset_index(drop=True)
    w = pd.read_parquet(MOBS['M0'][0], columns=['agent_id', 'origin_node', 'dest_node'])
    pw = w.groupby(['origin_node', 'dest_node']).size().rename('n').reset_index()
    e = ex[['origin_node', 'dest_node', 'calle']].drop_duplicates().merge(pw, on=['origin_node', 'dest_node'])
    o = cand.assign(score=cand.calle.map(e.n.groupby(e.calle).sum()).fillna(0) * cand.gap).sort_values('score', ascending=False)
    ref = pd.read_parquet(REV / 'sel' / 'M0__principal.parquet')
    print('control: ranking idéntico a flujo__400 evaluado =', set(take(o, 400)) == set(ref[(ref.rule == 'flujo') & (ref.km == 400)].calle), flush=True)
    return o


def scenarios(o):
    f400 = set(take(o, 400)); sail = {k: set(take(o, k)) for k in SAIL_KM}
    tree = lambda c, g: c + g * (np.maximum(c, TARGET) - c)
    sc = {}
    for g in GROW + [1.0]:
        if g < 1:
            sc[f'{TAG}_tree{int(100 * g)}__400'] = lambda cal, c, g=g: np.where(cal.isin(f400), tree(c, g), c)
        sc[f'{TAG}_bridge{int(100 * g)}__400'] = lambda cal, c, g=g: np.where(cal.isin(sail[50]), np.maximum(SAIL, tree(c, g)),
                                                                         np.where(cal.isin(f400), tree(c, g), c))
    for k in SAIL_KM:
        sc[f'{TAG}_sail__{k}'] = lambda cal, c, k=k: np.where(cal.isin(sail[k]), np.maximum(c, SAIL), c)
    return sc


def build(ex, sc):
    out = REV / 'delta' / 'M0'
    for name, fn in sc.items():
        fp = out / f'{name}.parquet'
        if fp.exists():
            continue
        new = fn(ex.calle, ex.can.values)
        d = (ex.len * (new - ex.can)).groupby([ex.origin_node, ex.dest_node]).sum()
        rl = ex.groupby(['origin_node', 'dest_node']).route_length_m.first()
        d = (d / rl.reindex(d.index)).rename('delta').reset_index()
        save(d[d.delta > 0], fp)


def table():
    import glob
    names = ['base', 'flujo__400'] + [f'{TAG}_tree{int(100 * g)}__400' for g in GROW] + [f'{TAG}_bridge{int(100 * g)}__400' for g in GROW + [1.0]] + \
            [f'{TAG}_sail__{k}' for k in SAIL_KM]
    fs = [f for f in glob.glob(str(REV / 'eval' / 'M0__principal__none' / '*.parquet')) if Path(f).stem.rsplit('__', 2)[0] in names]
    D = pd.concat([pd.read_parquet(f).assign(scen=Path(f).stem.rsplit('__', 2)[0], k=Path(f).stem) for f in fs])
    city = D.groupby(['scen', 'k']).heat_load.sum().groupby('scen').mean()
    if 'flujo__400' not in city:       # evaluated in the original arbolado runs
        T = pd.read_csv(REV / 'rev_resultados.csv')
        P = T[(T.mob == 'M0') & (T.metric == 'principal') & (T.behav == 'none') & (T.km == 400) & (T.rule == 'flujo')]
        av_full = float(P.burden_averted_pct.iloc[-1])
    else:
        av_full = 100 * (1 - city['flujo__400'] / city['base'])
    av = {n: 100 * (1 - city[n] / city['base']) for n in names[2:]}
    trees = pd.Series({0.0: 0.0, **{g: av[f'{TAG}_tree{int(100 * g)}__400'] for g in GROW}, 1.0: av_full})
    sail50 = av[f'{TAG}_sail__50']
    bridge = pd.Series({0.0: sail50, **{g: av[f'{TAG}_bridge{int(100 * g)}__400'] for g in GROW + [1.0]}})
    lines = ['Carga evitada (%) en días de prueba, mismas calles priorizadas por flujo:',
             '  Árboles 400 km según crecimiento de la copa: ' + ', '.join(f'{int(100 * g)}% → {v:.2f}' for g, v in trees.items()),
             '  Toldos/velas (sombra 0,8, inmediata): ' + ', '.join(f'{k} km → {av[f"{TAG}_sail__{k}"]:.2f}' for k in SAIL_KM),
             '  Puente (toldos 50 km + árboles 400 km creciendo): ' + ', '.join(f'{int(100 * g)}% → {v:.2f}' for g, v in bridge.items())]
    rows = []
    years = np.arange(0, 31)
    for half in [6, 10, 15]:                                      # SUPUESTO: años hasta la mitad de la copa
        g = 1 / (1 + np.exp(-(years - half) / (half / 4)))
        g = (g - g[0]) / (1 - g[0])
        tr = np.interp(g, trees.index, trees.values)
        br = np.maximum(np.interp(g, bridge.index, bridge.values), tr)
        for y in [1, 5, 10, 15, 20, 30]:
            rows.append(dict(mitad_copa_anios=half, anio=y, arboles=tr[y], toldos25=av[f'{TAG}_sail__25'], toldos50=sail50,
                             toldos100=av[f'{TAG}_sail__100'], puente=br[y]))
        cross = {k: next((int(y) for y in years if tr[y] >= av[f'{TAG}_sail__{k}']), None) for k in SAIL_KM}
        lines.append(f'  [mitad de la copa a los {half} años] los árboles igualan a los toldos de 25/50/100 km en el año '
                     f'{cross[25]}/{cross[50]}/{cross[100]}; acumulado 10 años: árboles {tr[1:11].sum():.0f}, toldos 50 km {10 * sail50:.0f}, '
                     f'puente {br[1:11].sum():.0f} (%·año)')
    O = pd.DataFrame(rows); O.to_csv(REV / 'sombra_tipos_resultados.csv', index=False)
    lines.append('\n' + O.round(2).to_string(index=False))
    (REV / 'sombra_tipos_resultados.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    T, R, ex = exploded('M0')
    sc = scenarios(flow_order(ex))
    build(ex, sc)
    todo = [('M0', 'principal', 'none', n, d, s) for n in sc for d in days(TEST) for s in SEEDS
            if not ok(eval_path('M0', 'principal', 'none', n, d, s), 'heat_load')]
    run_pool(run_eval, sorted(todo), 'tipos de sombra')
    table()
