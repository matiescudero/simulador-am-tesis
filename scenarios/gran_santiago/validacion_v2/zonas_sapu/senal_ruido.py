# -*- coding: utf-8 -*-
"""Didactic signal-vs-noise accounting (descriptive, no new test): excess deaths on hot days attributable to the city index
(A1 slope) vs Poisson noise, in time and across municipalities under the generous scenario where all excess follows k_c."""
import glob, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT/'scenarios/gran_santiago/validacion_v2'
E = pd.concat([pd.read_parquet(f, columns=['fecha','CUT','heat_load']) for f in sorted(glob.glob(str(V/'mes_*.parquet')))])
manz = pd.read_parquet(ROOT/'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT','n_edad_60_mas'])
manz['CUT'] = (manz.MANZENT.astype('int64')//10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
cal = pd.date_range(E.fecha.min(), E.fecha.max())
city = (E.groupby('fecha').heat_load.sum()/am_c.sum()).reindex(cal).rolling(3,min_periods=3).mean()
ec = (E.groupby(['fecha','CUT']).heat_load.sum().unstack()/am_c).reindex(cal).rolling(3,min_periods=3).mean()
D = pd.read_parquet(V/'muertes_comuna_edad_dia.parquet').groupby(['COD_COMUNA','fecha']).deaths.sum().unstack(0).fillna(0)
D.columns = D.columns.astype(int)
seas = np.where(cal.month>=11, cal.year+1, cal.year)
days = cal[np.isin(cal.month,[11,12,1,2,3]) & (seas>=2011) & ~np.isin(cal.year,[2020,2021,2022]) & city.notna().values]
D = D.reindex(days).fillna(0)[am_c.index]
x = city.loc[days]; sd = x.std(); z = (x - x.median())/sd
hot = days[x >= x.quantile(0.9)]
k = ec.loc[hot].mean()/city.loc[hot].mean()
print(f'días de verano analizados {len(days)} | días calurosos (10% más alto) {len(hot)}')
print(f'muertes 60+ por día (ciudad): media {D.sum(axis=1).mean():.1f}')
print(f'ÍNDICE EN EL TIEMPO: día caluroso típico / día mediano = {x.loc[hot].median()/x.median():.1f} veces | P90/P10 de días = {x.quantile(.9)/x.quantile(.1):.1f}')
print(f'ÍNDICE EN EL ESPACIO: comuna más alta / más baja (k) = {k.max()/k.min():.2f} | DE de k = {k.std():.3f}')
b = 0.036   # log RR per SD of the city index, average of the age-specific A1 estimates (0.024/0.031/0.052)
dh = D.loc[hot]
exc_city = (dh.sum(axis=1)*(1-np.exp(-b*z.loc[hot]))).sum()
tot_hot = dh.values.sum()
print(f'\nTIEMPO: muertes en días calurosos {tot_hot:.0f}; exceso atribuible al índice ≈ {exc_city:.0f} | ruido aleatorio (raíz) ≈ {np.sqrt(tot_hot):.0f} → señal/ruido ≈ {exc_city/np.sqrt(tot_hot):.1f}')
# spatial: generous scenario, ALL of the excess follows k
dc = dh.sum()
share_k = dc*k/ (dc*k).sum(); share_u = dc/dc.sum()
sig = (share_k-share_u)*exc_city
noise = np.sqrt(dc)
print(f'\nESPACIO (escenario generoso: TODO el exceso sigue a k): muertes en días calurosos por comuna, mediana {dc.median():.0f}')
print(f'  diferencia que el modelo predice por comuna (vs sin patrón): mediana |{sig.abs().median():.1f}| muertes en 15 veranos, máx {sig.abs().max():.1f}')
print(f'  ruido aleatorio por comuna: mediana {noise.median():.0f} muertes → señal/ruido mediana {(sig.abs()/noise).median():.2f}')
east = [13123,13132,13114,13113,13115,13120]
se, ne = sig[east].sum(), np.sqrt(dc[east].sum())
print(f'  mejor contraste posible, 6 comunas del oriente juntas: {se:+.0f} muertes vs ruido {ne:.0f} → {se/ne:.2f}')
for frac in (0.25,):
    print(f'  si solo el {int(frac*100)}% del exceso pasara por caminar: oriente {frac*se:+.0f} vs ruido {ne:.0f}')
