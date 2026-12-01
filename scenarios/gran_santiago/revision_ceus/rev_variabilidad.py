# -*- coding: utf-8 -*-
"""CEUS revision — variability of the decision experiment (principal configuration, test days).
Uses the stored evaluation runs (9 test days × 3 seeds); no new simulations.
  1. Between-seed variation: SD and range of the burden averted across the 3 seeds of each day, averaged over days.
  2. Between-day variation: min–max and P10–P90 of the day means (seeds averaged) across the 9 test days.
  3. Ranking robustness: number of test days (and day × seed runs) in which the flow rule beats the best rival
     (static, street-level residential, lowest canopy or random).
Writes rev_variabilidad.csv (per rule × budget), rev_variabilidad_resumen.csv (per budget) and rev_variabilidad.txt."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from rev_common import ARB, REV

COLS = ['scen', 'fecha', 'semilla', 'heat_load']
old = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ARB / 'evaluacion' / '*.parquet'))]).rename(columns={'escenario': 'scen'})
old['scen'] = old.scen.str.replace('simulador__', 'simulador_principal__')
old['fecha'] = old.fecha.astype(str); old['semilla'] = old.semilla.astype(str).str.replace('s', '')
new = []
for f in glob.glob(str(REV / 'eval' / 'M0__principal__none' / '*.parquet')):
    scen, fecha, seed = Path(f).stem.rsplit('__', 2)
    d = pd.read_parquet(f, columns=['heat_load']); d['scen'], d['fecha'], d['semilla'] = scen, fecha, seed.replace('s', '')
    new.append(d)
tot = lambda d: d.groupby(['scen', 'fecha', 'semilla']).heat_load.sum().unstack('scen')
city = tot(pd.concat(new)[COLS]).combine_first(tot(old[COLS]))   # a scenario present in both sources counts once
base = city['base']
av = (100 * (1 - city.drop(columns='base').div(base, axis=0))).dropna(axis=1, how='all')   # % averted per day × seed
av.columns = pd.MultiIndex.from_tuples([tuple(c.rsplit('__', 1)) for c in av.columns], names=['rule', 'km'])
ndays, nruns = av.index.get_level_values('fecha').nunique(), len(av)

rows = []
for (rule, km), s in av.items():
    s = s.dropna()
    if s.index.get_level_values('fecha').nunique() < ndays:
        continue
    by_day = s.groupby('fecha')
    dm = by_day.mean()
    rows.append(dict(rule=rule, km=int(km), mean=s.mean(), seed_sd=by_day.std().mean(), seed_range=(by_day.max() - by_day.min()).mean(),
                     day_min=dm.min(), day_max=dm.max(), day_p10=dm.quantile(.1), day_p90=dm.quantile(.9), day_sd=dm.std()))
T = pd.DataFrame(rows).sort_values(['km', 'mean'], ascending=[True, False])
T.to_csv(REV / 'rev_variabilidad.csv', index=False)

L = [f'Principal configuration, test days: {ndays} days × {nruns // ndays} seeds = {nruns} runs',
     f'Baseline burden (°C·min, city total): mean {base.mean():,.0f}; between-seed CV within day {100 * (base.groupby("fecha").std() / base.groupby("fecha").mean()).mean():.3f}%; '
     f'between-day CV {100 * base.groupby("fecha").mean().std() / base.mean():.1f}%', '']
SUM = []
is_rival = lambda r: r.startswith(('SR_', 'aleatorio')) or r in ('estatico', 'vulnerabilidad', 'sin_arboles')
for km in sorted(T.km.unique()):
    a = av.xs(str(km), axis=1, level='km').dropna(axis=1)
    riv = a[[c for c in a.columns if is_rival(c)]]
    if 'flujo' not in a or riv.empty:
        continue
    d_fl, d_rv = a['flujo'].groupby('fecha').mean(), riv.groupby('fecha').mean()
    ratio_day = d_fl / d_rv.max(axis=1)
    L += [f'── {km} km ──', T[T.km == km].round(3).to_string(index=False),
          f'flow > best rival (best rival re-chosen each day): {int((d_fl > d_rv.max(axis=1)).sum())}/{ndays} days; '
          f'{int((a["flujo"] > riv.max(axis=1)).sum())}/{len(a)} day × seed runs',
          f'ratio flow / best rival per day: min {ratio_day.min():.2f}, max {ratio_day.max():.2f}; best rival per day: {sorted(set(d_rv.idxmax(axis=1)))}']
    best = d_rv.mean().idxmax()
    SUM.append(dict(km=km, ndays=ndays, days_flow_wins=int((d_fl > d_rv.max(axis=1)).sum()), nruns=len(a), runs_flow_wins=int((a['flujo'] > riv.max(axis=1)).sum()),
                    ratio_min=ratio_day.min(), ratio_max=ratio_day.max(), flow_day_min=d_fl.min(), flow_day_max=d_fl.max(), best_rival=best,
                    rival_day_min=d_rv[best].min(), rival_day_max=d_rv[best].max(), flow_seed_sd=a['flujo'].groupby('fecha').std().mean(),
                    seed_sd_max=a.groupby('fecha').std().mean().max()))
    if 'simulador_principal' in a:
        r = a['simulador_principal'].groupby('fecha').mean() / d_fl
        L.append(f'full-exposure rule as % of flow, per day: min {100 * r.min():.1f}, max {100 * r.max():.1f}')
    L.append('')
pd.DataFrame(SUM).to_csv(REV / 'rev_variabilidad_resumen.csv', index=False)
(REV / 'rev_variabilidad.txt').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
