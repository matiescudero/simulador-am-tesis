# -*- coding: utf-8 -*-
"""Threshold sensitivity + threshold-free exposure on 15 real days (protocolo_umbral_metrica.md)."""
import sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
SP = Path(__file__).parent
exec(open(SP / 'real_days.py', encoding='utf-8').read().split('rows, per_comuna, per_block')[0])   # cfg, EVENTS, profiles, w, am, va, ...
THR = np.round(np.arange(20, 32.01, 0.5), 1)
cfg = replace(cfg, exposure_thresholds=tuple(THR))
cols = [f'dm_{t:.1f}' for t in THR]
agg_c, agg_v, agg_free = [], [], []
for ev, first in EVENTS.items():
    prof, info = profiles(first)
    for seed in [5, 11, 22]:
        a = build_agents(w, nmin, nmax, config=cfg, seed=seed)
        _, _, days = run_multiday(a, prof, config=cfg, seed=seed, snapshot_every=None)
        for dn, d in enumerate(days, 1):
            key = dict(evento=ev, dia=dn, semilla=seed)
            g = d.groupby(['CUT', 'age_band'])[cols].sum(); g['n'] = d.groupby(['CUT', 'age_band']).size()
            agg_c.append(g.reset_index().assign(**key))
            f = d.groupby('CUT').agg(walk_min=('walk_min', 'mean'), wbgt_walk=('wbgt_walk_mean', 'mean'), n=('walk_min', 'size'))
            agg_free.append(f.reset_index().assign(**key))
            fv = d.groupby('vuln_group').agg(walk_min=('walk_min', 'mean'), wbgt_walk=('wbgt_walk_mean', 'mean'))
            agg_v.append(fv.reset_index().assign(**key))
        print(ev, seed, 'ok', flush=True)
C = pd.concat(agg_c); F = pd.concat(agg_free); V = pd.concat(agg_v)
C.to_parquet(OUT / 'umbral_agregados_comuna_edad.parquet'); F.to_csv(OUT / 'exposicion_sin_umbral_comuna.csv', index=False)
V.to_csv(OUT / 'exposicion_sin_umbral_vuln.csv', index=False)

DELTAS = {'0/0/0': (0, 0, 0), '0/1/2': (0, 1, 2), '0/1,5/3 (actual)': (0, 1.5, 3), '0/2/4': (0, 2, 4)}
BANDS = ['60-69', '70-79', '80+']
res = []
ref_burden = {}
Cm = C.groupby(['evento', 'dia', 'CUT', 'age_band']).mean(numeric_only=True).reset_index()   # mean over seeds
for (ev, dn), g in Cm.groupby(['evento', 'dia']):
    for dname, dl in DELTAS.items():
        for th in range(24, 31):
            sums, per_walker = {}, {}
            for b, dd in zip(BANDS, dl):
                col = f'dm_{th - dd:.1f}'
                gb = g[g.age_band == b].set_index('CUT')
                sums[b] = gb[col]; per_walker[b] = gb[col].sum() / gb.n.sum()
            tot = pd.concat(sums, axis=1).fillna(0).sum(axis=1)
            burden = tot / am.reindex(tot.index)
            if burden.sum() == 0:
                continue
            s = burden.to_frame('b').assign(va=va.reindex(burden.index)).sort_values('va')
            r = np.corrcoef(burden, va.reindex(burden.index))[0, 1]
            gap = s.b.tail(5).mean() / max(s.b.head(5).mean(), 1e-9)
            if th == 27 and dname == '0/1,5/3 (actual)':
                ref_burden[(ev, dn)] = burden
            res.append(dict(evento=ev, dia=dn, desfase=dname, umbral=th, r=r, brecha=gap, burden=burden,
                            pw60=per_walker['60-69'], pw70=per_walker['70-79'], pw80=per_walker['80+']))
R = pd.DataFrame(res)
R['spearman_ref'] = [spearmanr(x.burden, ref_burden[(x.evento, x.dia)].reindex(x.burden.index))[0] if (x.evento, x.dia) in ref_burden else np.nan
                     for x in R.itertuples()]
R['C1'] = (R.r >= 0.4) & (R.brecha >= 1.3)
R['C2'] = R.spearman_ref >= 0.9
R['C3'] = (R.pw80 > R.pw70) & (R.pw70 > R.pw60)
R.drop(columns='burden').to_csv(OUT / 'sensibilidad_umbral.csv', index=False)
pd.set_option('display.width', 220)
print('\n===== % de combinaciones (15 días × umbral) donde se cumple cada afirmación, por desfase de edad =====')
print(R.groupby('desfase')[['C1', 'C2', 'C3']].mean().mul(100).round(0).to_string())
print(f'TOTAL: C1 {100*R.C1.mean():.0f}% | C2 {100*R.C2.mean():.0f}% | C3 {100*R.C3.mean():.0f}%  (n={len(R)})')
print('\n===== Por umbral base (todas las variantes de desfase) =====')
print(R.groupby('umbral')[['r', 'brecha', 'spearman_ref']].median().round(2).join(R.groupby('umbral')[['C1', 'C2', 'C3']].mean().mul(100).round(0)).to_string())
print('\n===== Razón por caminante 80+/60–69 (mediana) por desfase =====')
R['ratio80'] = R.pw80 / R.pw60.replace(0, np.nan)
print(R.groupby('desfase').ratio80.median().round(2).to_string())
print('\n===== Exposición sin umbral por vulnerabilidad (media de los 15 días y semillas) =====')
print(V.groupby('vuln_group')[['walk_min', 'wbgt_walk']].mean().round(2).to_string())
Fm = F.groupby('CUT')[['walk_min', 'wbgt_walk']].mean()
print('corr comunal con % vuln alta: minutos caminando', round(np.corrcoef(Fm.walk_min, va.reindex(Fm.index))[0, 1], 2),
      '| WBGT medio al caminar', round(np.corrcoef(Fm.wbgt_walk, va.reindex(Fm.index))[0, 1], 2))
