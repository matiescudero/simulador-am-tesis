# -*- coding: utf-8 -*-
"""Spatial validation, exactly as fixed in protocolo_validacion_espacial.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import patsy
import statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
SP = Path(__file__).parent
BANCO = ROOT / 'scenarios' / 'gran_santiago' / 'banco_v7'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
LO, HI = np.array([26.0, 15.0, 700.0]), np.array([38.0, 50.0, 1050.0])

# ── deaths by comuna × day ──
fp = SP / 'val_deaths_comuna.parquet'
if not fp.exists():
    cols = ['FECHA_DEF', 'EDAD_TIPO', 'EDAD_CANT', 'COD_COMUNA', 'DIAG1']
    parts = []
    for f in ['DEFUNCIONES_FUENTE_DEIS_1990_2023_CIFRAS_OFICIALES.csv', 'DEFUNCIONES_FUENTE_DEIS_2024_2026_23062026.csv']:
        for ch in pd.read_csv(ROOT / 'data' / 'egresos' / f, encoding='latin-1', sep=';', usecols=cols, chunksize=500_000,
                              dtype={'DIAG1': str}):
            parts.append(ch[(ch.EDAD_TIPO == 1) & (ch.EDAD_CANT >= 60) & ch.COD_COMUNA.isin(COMUNAS)])
    dd = pd.concat(parts)
    dd['fecha'] = pd.to_datetime(dd.FECHA_DEF, errors='coerce')
    dg = dd.DIAG1.fillna('').str.upper()
    dd = dd[(dd.fecha.dt.year >= 1997) & ~dg.str[0].isin(list('STVWXY')) & ~dg.str[:3].isin(['U07', 'U09', 'U10'])]
    dd.groupby(['COD_COMUNA', 'fecha']).size().rename('deaths').reset_index().to_parquet(fp)
dc = pd.read_parquet(fp)

# ── emulator → comuna exposure per day ──
manz = gpd.read_parquet(ROOT / 'data' / 'processed' / 'censo' / 'manzanas_gran_santiago_sim.parquet')
manz['CUT'] = (manz['MANZENT'].astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT')['n_edad_60_mas'].sum().reindex(COMUNAS)
vuln_c = manz.groupby('CUT').apply(lambda g: np.average(g['vuln_group'] == 'alta', weights=g['n_edad_60_mas'] + 1e-9)).reindex(COMUNAS)
ref = manz[['MANZENT', 'CUT']]
design = pd.read_parquet(BANCO / 'design.parquet')[['T_max', 'HR_min', 'Rs_max']].values
Y = []
for i in range(len(design)):
    v = ref.merge(pd.read_parquet(BANCO / 'vectors' / f'risk_{i:03d}.parquet')[['MANZENT', 'n_agents', 'heat_mean']],
                  on='MANZENT', how='left').fillna(0.0)
    Y.append(v.heat_mean.values); n_ag = v.n_agents.values
Y = np.vstack(Y)
G = np.zeros((len(ref), len(COMUNAS)))            # manzana → comuna burden per older adult
for j, c in enumerate(COMUNAS):
    m = (ref.CUT == c).values
    G[m, j] = n_ag[m] / am_c[c]
g_city = n_ag / am_c.sum()
sc = StandardScaler().fit(design); pca = PCA(12).fit(Y); W = pca.transform(Y)
gps = [GaussianProcessRegressor(ConstantKernel(1.0) * RBF([1.0] * 3) + WhiteKernel(1e-3), normalize_y=True,
                                n_restarts_optimizer=2, random_state=0).fit(sc.transform(design), W[:, k]) for k in range(12)]

v = pd.read_parquet(SP / 'val_data.parquet')           # daily ERA5 + in_domain (summer days)
Xc = np.clip(v[['T_max', 'HR_min', 'Rs_max']].values, LO, HI)
Wp = np.column_stack([g.predict(sc.transform(Xc)) for g in gps])
comp_G, mean_G = pca.components_ @ G, pca.mean_ @ G
comp_g, mean_g = pca.components_ @ g_city, pca.mean_ @ g_city
expo = pd.DataFrame(Wp @ comp_G + mean_G, index=v.index, columns=COMUNAS)
expo_city = pd.Series(Wp @ comp_g + mean_g, index=v.index)

full_idx = pd.date_range(v.index.min(), v.index.max())
expo_l = expo.reindex(full_idx).rolling(3, min_periods=3).mean().loc[v.index]
city_l = expo_city.reindex(full_idx).rolling(3, min_periods=3).mean().loc[v.index]
days = v[(v.T_max >= 26) & (v.T_max <= 38) & ~v.index.year.isin([2020, 2021, 2022])].index
days = days[city_l.loc[days].notna()]
hot = days[v.loc[days, 'T_max'] >= v.loc[days, 'T_max'].quantile(0.9)]
k_c = expo_l.loc[hot].mean() / city_l.loc[hot].mean()
print('k_c (exposición relativa en días calurosos):\n', k_c.round(2).sort_values().to_string())
print('corr(k_c, vuln_c) =', round(np.corrcoef(k_c, vuln_c)[0, 1], 2))
print('corr temporal media de índice_c con índice_ciudad:',
      round(np.mean([np.corrcoef(expo_l.loc[days, c], city_l.loc[days])[0, 1] for c in COMUNAS]), 3))

# ── long panel ──
P = pd.DataFrame([(c, t) for c in COMUNAS for t in days], columns=['c', 'fecha'])
P = P.merge(dc.rename(columns={'COD_COMUNA': 'c'}), on=['c', 'fecha'], how='left').fillna({'deaths': 0})
P['idx_c'] = expo_l.loc[days].stack().rename_axis(['fecha', 'c']).reindex(pd.MultiIndex.from_frame(P[['fecha', 'c']])).values
P['idx_city'] = city_l.loc[P.fecha].values
P['vuln'] = vuln_c.loc[P.c].values; P['k'] = k_c.loc[P.c].values
P['vuln_z'] = (P.vuln - vuln_c.mean()) / vuln_c.std(); P['k_z'] = (P.k - k_c.mean()) / k_c.std()
P['season'] = np.where(P.fecha.dt.month >= 11, P.fecha.dt.year + 1, P.fecha.dt.year)
P['dos'] = (P.fecha - pd.to_datetime((P.season - 1).astype(str) + '-11-01')).dt.days
P['t'] = (P.fecha - P.fecha.min()).dt.days
P['dow'] = P.fecha.dt.dayofweek
P['c'] = P.c.astype(str)
print(f'panel: {len(P):,} filas, {P.deaths.sum():,.0f} muertes, {len(days)} días')

CONF = 'C(c) + C(c):cr(t, df=10) + cr(dos, df=4) + C(dow)'
A = {'A1': ' + idx_city', 'A2': ' + idx_c', 'A3': ' + idx_city + idx_city:vuln_z',
     'A4': ' + idx_city + idx_city:vuln_z + idx_city:k_z'}
Xs = {k: patsy.dmatrix(CONF + f, P, return_type='dataframe') for k, f in A.items()}
y = P.deaths.values
fam = sm.families.Poisson()


class PoissonFit:
    """Poisson IRLS via normal equations (X'WX is ~400x400): same MLE as sm.GLM, without the n×p lstsq copies."""
    def __init__(self, X, y, names=None, tol=1e-9, maxit=50):
        X = np.asarray(X, dtype=np.float64)
        mu = np.full(len(y), y.mean() + 0.1)
        eta = np.log(mu); dev_old = np.inf
        for _ in range(maxit):
            z = eta + (y - mu) / mu
            XtW = X.T * mu
            b = np.linalg.lstsq(XtW @ X, XtW @ z, rcond=None)[0]
            eta = X @ b; mu = np.exp(eta)
            dev = fam.deviance(y, mu)
            if abs(dev_old - dev) < tol * (1 + dev): break
            dev_old = dev
        XtWX = (X.T * mu) @ X
        rank = np.linalg.matrix_rank(XtWX)
        self.params, self.deviance = pd.Series(b, index=names), dev
        self.df_resid = len(y) - rank
        self.scale = np.sum((y - mu) ** 2 / mu) / self.df_resid
        self.bse = pd.Series(np.sqrt(np.diag(np.linalg.pinv(XtWX)) * self.scale), index=names)
        self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.params / self.bse)), index=names)
    def predict(self, X):
        return np.exp(np.asarray(X, dtype=np.float64) @ self.params.values)


fits = {k: PoissonFit(X.values, y, list(X.columns)) for k, X in Xs.items()}
cv = {k: 0.0 for k in A}
for s in P.season.unique():
    tr, te = (P.season != s).values, (P.season == s).values
    for k, X in Xs.items():
        f = PoissonFit(X.values[tr], y[tr], list(X.columns))
        cv[k] += fam.deviance(y[te], f.predict(X.values[te]))
    print('CV temporada', s, flush=True)
print('\n===== TEST A (panel comuna × día) =====')
for k in A:
    print(f'{k}: desviación={fits[k].deviance:,.1f}  LOSO-CV={cv[k]:,.1f}  dispersión={fits[k].scale:.2f}')
print(f'A2 - A1 (negativo = la exposición espacial ajusta mejor): en muestra {fits["A2"].deviance - fits["A1"].deviance:+.1f} | CV {cv["A2"] - cv["A1"]:+.1f}')
for k in ['A3', 'A4']:
    f = fits[k]
    for term in [t for t in f.params.index if ':' in t and 'idx_city' in t and 'C(' not in t]:
        print(f'{k} {term}: coef={f.params[term]:.5f} se={f.bse[term]:.5f} p={f.pvalues[term]:.3g}')
F = (fits['A3'].deviance - fits['A4'].deviance) / fits['A4'].scale
print(f'F(A4 vs A3: k_c sobre vulnerabilidad) = {F:.2f}, p = {stats.f.sf(F, 1, fits["A4"].df_resid):.3g}')

# ── Test B: per-comuna RR + meta-regression ──
rows = []
for c, g in P.groupby('c'):
    X = patsy.dmatrix('cr(t, df=10) + cr(dos, df=4) + C(dow) + idx_city', g, return_type='dataframe')
    f = sm.GLM(g.deaths.values, X, family=fam).fit(scale='X2')
    rows.append(dict(c=int(c), b=10 * f.params['idx_city'], se=10 * f.bse['idx_city'], deaths=g.deaths.sum()))
B = pd.DataFrame(rows).set_index('c')
B['k'] = k_c.loc[B.index]; B['vuln'] = vuln_c.loc[B.index]
print('\n===== TEST B (meta-regresión, log RR por 10 unidades de índice_ciudad) =====')
for form in [['k'], ['vuln'], ['k', 'vuln']]:
    Xm = sm.add_constant((B[form] - B[form].mean()) / B[form].std())
    m = sm.WLS(B.b, Xm, weights=1 / B.se**2).fit()
    print(f'{"+".join(form):7s} R2={m.rsquared:.2f} | ' + ' | '.join(
        f'{t}: {m.params[t]:+.4f} [{m.conf_int().loc[t, 0]:+.4f}, {m.conf_int().loc[t, 1]:+.4f}] p={m.pvalues[t]:.3f}' for t in form))
print('corr ponderada simple b~k:', round(np.corrcoef(B.b, B.k)[0, 1], 2), '| b~vuln:', round(np.corrcoef(B.b, B.vuln)[0, 1], 2))
B.to_csv(SP / 'val_spatial_comunas.csv')
