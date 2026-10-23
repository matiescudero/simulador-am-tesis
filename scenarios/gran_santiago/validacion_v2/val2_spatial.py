# -*- coding: utf-8 -*-
"""Spatial validation v2 — exactly as fixed in protocolo_validacion_espacial_v2.md (+ amendment 1).
Usage: python val2_spatial.py [principal|completo|u25]   (default: principal = 2011–2026, principal index)."""
import sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'principal'
Y0 = 1997 if MODE == 'completo' else 2011
COL = 'dm_25.0' if MODE == 'u25' else 'heat_load'
fam = sm.families.Poisson()

# ── exposure by comuna and city ──
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', COL]) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
vuln_c = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
ec = E.groupby(['fecha', 'CUT'])[COL].sum().unstack()
idx_c = ec / am_c.reindex(ec.columns)
idx_city = ec.sum(axis=1) / am_c.sum()
cal = pd.date_range(idx_c.index.min(), idx_c.index.max())
idx_c_l = idx_c.reindex(cal).rolling(3, min_periods=3).mean()
idx_city_l = idx_city.reindex(cal).rolling(3, min_periods=3).mean()
days = idx_city_l.dropna().index
days = days[days.month.isin([11, 12, 1, 2, 3]) & ~days.year.isin([2020, 2021, 2022]) & (days.year >= Y0)]
hot = days[idx_city_l.loc[days] >= idx_city_l.loc[days].quantile(0.9)]
k_c = idx_c_l.loc[hot].mean() / idx_city_l.loc[hot].mean()
print(f'[{MODE}] días {len(days)} ({days.min().date()}–{days.max().date()}), comunas {len(k_c)}, corr(k_c, vuln_c) = {np.corrcoef(k_c, vuln_c.reindex(k_c.index))[0, 1]:.2f}')

# ── panel stratum (comuna × age) × day ──
D = pd.read_parquet(V / 'muertes_comuna_edad_dia.parquet')
AGES = ['60-74', '75-84', '85+']
P = pd.MultiIndex.from_product([k_c.index, AGES, days], names=['c', 'edad', 'fecha']).to_frame(index=False)
P = P.merge(D.rename(columns={'COD_COMUNA': 'c'}), on=['c', 'edad', 'fecha'], how='left').fillna({'deaths': 0})
P['idx_c'] = idx_c_l.stack().reindex(pd.MultiIndex.from_frame(P[['fecha', 'c']])).values
P['idx_city'] = idx_city_l.reindex(P.fecha).values
P['k_z'] = ((k_c - k_c.mean()) / k_c.std()).reindex(P.c).values
vz = (vuln_c - vuln_c.reindex(k_c.index).mean()) / vuln_c.reindex(k_c.index).std()
P['vuln_z'] = vz.reindex(P.c).values
P['season'] = np.where(P.fecha.dt.month >= 11, P.fecha.dt.year + 1, P.fecha.dt.year)
P['dos'] = (P.fecha - pd.to_datetime((P.season - 1).astype(str) + '-11-01')).dt.days
P['t'] = (P.fecha - P.fecha.min()).dt.days / 365.25
P['dow'] = P.fecha.dt.dayofweek
P['s'] = P.c.astype(str) + '_' + P.edad
sc = P.idx_city.std()                                             # common scale for both exposures
P['idx_city'] /= sc; P['idx_c'] /= sc
print(f'panel: {len(P):,} filas, {int(P.deaths.sum()):,} muertes, {P.s.nunique()} estratos')


class PoissonFit:
    """Poisson IRLS via normal equations (same MLE as sm.GLM, low memory)."""
    def __init__(self, X, y, names=None, tol=1e-9, maxit=60):
        X = np.asarray(X, dtype=np.float64)
        mu = np.full(len(y), y.mean() + 0.1); eta = np.log(mu); dev_old = np.inf
        for _ in range(maxit):
            z = eta + (y - mu) / mu
            XtW = X.T * mu
            b = np.linalg.lstsq(XtW @ X, XtW @ z, rcond=None)[0]
            eta = X @ b; mu = np.exp(eta)
            dev = fam.deviance(y, mu)
            if abs(dev_old - dev) < tol * (1 + dev): break
            dev_old = dev
        XtWX = (X.T * mu) @ X
        self.params, self.deviance = pd.Series(b, index=names), dev
        self.df_resid = len(y) - np.linalg.matrix_rank(XtWX)
        self.scale = np.sum((y - mu) ** 2 / mu) / self.df_resid
        self.bse = pd.Series(np.sqrt(np.diag(np.linalg.pinv(XtWX)) * self.scale), index=names)
        self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.params / self.bse)), index=names)
    def predict(self, X):
        return np.exp(np.asarray(X, dtype=np.float64) @ self.params.values)


CONF = 'C(s) + C(s):t + cr(t, df=5) + cr(dos, df=4) + C(dow)'
A = {'A1': ' + idx_city:C(edad)', 'A2': ' + idx_c:C(edad)',
     'A3': ' + idx_city:C(edad) + idx_city:vuln_z', 'A4': ' + idx_city:C(edad) + idx_city:vuln_z + idx_city:k_z'}
y = P.deaths.values.astype(float)
Xs = {k: patsy.dmatrix(CONF + f, P, return_type='dataframe') for k, f in A.items()}
fits = {k: PoissonFit(X.values, y, list(X.columns)) for k, X in Xs.items()}
cv = {k: 0.0 for k in A}
seasons = P.season.values; strata = P.s.values
for s_ in np.unique(seasons):
    tr, te = seasons != s_, seasons == s_
    for k, X in Xs.items():
        f = PoissonFit(X.values[tr], y[tr], list(X.columns))
        mu = f.predict(X.values[te]); yt, st = y[te], strata[te]
        # level of each stratum in the held-out season re-fitted on that season (identical for all models)
        tot_y = pd.Series(yt).groupby(st).transform('sum').values; tot_mu = pd.Series(mu).groupby(st).transform('sum').values
        mu = mu * np.where(tot_mu > 0, tot_y / tot_mu, 1.0)
        cv[k] += fam.deviance(yt, np.maximum(mu, 1e-12))
    print('  CV temporada', s_, flush=True)
print(f'\n===== TEST A [{MODE}] =====')
for k in A:
    print(f'{k}: desviación {fits[k].deviance:,.1f} | LOSO-CV {cv[k]:,.1f} | dispersión {fits[k].scale:.3f}')
dA, dCV = fits['A2'].deviance - fits['A1'].deviance, cv['A2'] - cv['A1']
print(f'A2 − A1 (negativo = la exposición espacial del simulador explica mejor): en muestra {dA:+.2f} | fuera de muestra {dCV:+.2f}')
print(f'CRITERIO 1 (A2 mejor que A1 en muestra Y fuera de muestra): {"SÍ" if (dA < 0 and dCV < 0) else "NO"}')
for k in ['A3', 'A4']:
    for term in [t for t in fits[k].params.index if t in ('idx_city:vuln_z', 'idx_city:k_z')]:
        print(f'{k} {term}: coef {fits[k].params[term]:+.4f} (se {fits[k].bse[term]:.4f}, p {fits[k].pvalues[term]:.3g})')
kz = fits['A4'].params['idx_city:k_z']; pk = fits['A4'].pvalues['idx_city:k_z']
print(f'CRITERIO 2 (k_z > 0 con p < 0,05 en A4): {"SÍ" if (kz > 0 and pk < 0.05) else "NO"}')
print('efecto por edad en A1 (log RR por 1 DE del índice de ciudad):',
      {t.split('[T.')[-1].split(']')[0] if 'T.' in t else t: round(v, 4) for t, v in fits['A1'].params.items() if 'idx_city:C(edad)' in t})

# ── Test B ──
rows = []
for s_, g in P.groupby('s'):
    X = patsy.dmatrix('t + cr(t, df=5) + cr(dos, df=4) + C(dow) + idx_city', g, return_type='dataframe')
    f = sm.GLM(g.deaths.values, X, family=fam).fit(scale='X2')
    rows.append(dict(s=s_, c=int(s_.split('_')[0]), edad=s_.split('_')[1], b=f.params['idx_city'], se=f.bse['idx_city']))
B = pd.DataFrame(rows); B['k'] = k_c.reindex(B.c).values; B['vuln'] = vuln_c.reindex(B.c).values
B = B[np.isfinite(B.se) & (B.se > 0)]
print(f'\n===== TEST B [{MODE}]: log RR por 1 DE del índice de ciudad, por comuna × edad =====')
for form in ['k', 'vuln', 'k + vuln']:
    Xm = patsy.dmatrix('C(edad) + ' + form.replace('k', 'kz').replace('vuln', 'vz') if False else 'C(edad) + ' + form, B.assign(k=(B.k - B.k.mean()) / B.k.std(), vuln=(B.vuln - B.vuln.mean()) / B.vuln.std()), return_type='dataframe')
    m = sm.WLS(B.b.values, Xm, weights=1 / B.se.values**2).fit()
    terms = [t for t in Xm.columns if t in ('k', 'vuln')]
    print(f'{form:9s} | ' + ' | '.join(f'{t}: {m.params[t]:+.4f} [{m.conf_int().loc[t, 0]:+.4f}, {m.conf_int().loc[t, 1]:+.4f}] p={m.pvalues[t]:.3f}' for t in terms))
B.to_csv(V / f'espacial_v2_estratos_{MODE}.csv', index=False)
pd.Series({'dA': dA, 'dCV': dCV, 'k_z': kz, 'p_k_z': pk}).to_csv(V / f'espacial_v2_resumen_{MODE}.csv')
