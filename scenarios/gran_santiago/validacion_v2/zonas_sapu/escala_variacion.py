# -*- coding: utf-8 -*-
"""Complementary, simulator only (added after the pre-check): real (noise-free) spatial variation of simulated per-capita
burden by scale. Walkers split in random halves; cov(half A, half B) estimates variance free of agent-sampling noise."""
import glob, numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
rng = np.random.default_rng(1)
w = pd.read_parquet(ROOT/'artifacts/gran_santiago_1a1_v7/walkers.parquet', columns=['agent_id','MANZENT'])
H = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT/'scenarios/gran_santiago/mitigacion/arbolado/entrenamiento/*.parquet')))])
w['hl'] = H.groupby('agent_id').heat_load.mean().reindex(w.agent_id).values
M = gpd.read_parquet(ROOT/'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT','n_edad_60_mas','geometry'])
M['CUT'] = (M.MANZENT.astype('int64')//10**9).astype(int)
rp = M.geometry.representative_point(); M['x'], M['y'] = rp.x.values, rp.y.values
M = pd.DataFrame(M.drop(columns='geometry'))
half = rng.random(len(w)) < 0.5
hA = w[half].groupby('MANZENT').hl.sum().reindex(M.MANZENT).fillna(0).values
hB = w[~half].groupby('MANZENT').hl.sum().reindex(M.MANZENT).fillna(0).values
city = (hA+hB).sum()/M.n_edad_60_mas.sum()
def stats_for(unit):
    g = pd.DataFrame({'u':unit,'A':hA,'B':hB,'am':M.n_edad_60_mas.values,'c':M.CUT.values})
    a = g.groupby('u').agg(A=('A','sum'),B=('B','sum'),am=('am','sum'))
    a = a[a.am>=50]
    kA, kB = a.A/(a.am/2)/city, a.B/(a.am/2)/city
    k = (a.A+a.B)/a.am/city
    wt = a.am
    m = np.average(k, weights=wt); sd = np.sqrt(np.average((k-m)**2, weights=wt))
    r = np.corrcoef(kA, kB)[0,1]   # split-half; reliability of the full-sample k = 2r/(1+r)
    rel = 2*r/(1+r)
    return len(a), int(a.am.median()), sd, rel, sd*np.sqrt(max(rel,0))
print('escala | unidades | AM mediana por unidad | DE de k | confiabilidad | DE "real" (sin ruido)')
for L in [250, 500, 1000, 2000, 4000]:
    u = (np.floor(M.x/L)).astype(int).astype(str)+'_'+(np.floor(M.y/L)).astype(int).astype(str)
    print(f'celda {L} m', *[round(v,3) if isinstance(v,float) else v for v in stats_for(u.values)])
print('manzana', *[round(v,3) if isinstance(v,float) else v for v in stats_for(M.MANZENT.values)])
print('comuna', *[round(v,3) if isinstance(v,float) else v for v in stats_for(M.CUT.values)])
# within-comuna share of the noise-free variance, cells 500m and 1km
for L in [500, 1000, 2000]:
    u = (np.floor(M.x/L)).astype(int).astype(str)+'_'+(np.floor(M.y/L)).astype(int).astype(str)
    g = pd.DataFrame({'u':u,'A':hA,'B':hB,'am':M.n_edad_60_mas.values,'c':M.CUT.values})
    a = g.groupby('u').agg(A=('A','sum'),B=('B','sum'),am=('am','sum'))
    a['c'] = g.groupby(['u','c']).am.sum().reset_index().sort_values('am').drop_duplicates('u',keep='last').set_index('u').c
    a = a[a.am>=50]
    kA, kB = a.A/(a.am/2)/city, a.B/(a.am/2)/city
    # covariance between halves = noise-free variance; decompose total and between-comuna parts
    def wcov(x,y,wt): mx,my=np.average(x,weights=wt),np.average(y,weights=wt); return np.average((x-mx)*(y-my),weights=wt)
    tot = wcov(kA,kB,a.am)
    cA = (kA*a.am).groupby(a.c).transform('sum')/a.am.groupby(a.c).transform('sum')
    cB = (kB*a.am).groupby(a.c).transform('sum')/a.am.groupby(a.c).transform('sum')
    btw = wcov(cA,cB,a.am)
    print(f'celda {L} m: varianza real de k dentro de comunas = {1-btw/tot:.0%}')
