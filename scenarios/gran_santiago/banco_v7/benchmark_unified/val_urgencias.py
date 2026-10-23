# -*- coding: utf-8 -*-
"""Validation with primary-care emergency visits (SAPU/SAR/SUR), exactly as fixed in protocolo_validacion_urgencias.md."""
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from dateutil.easter import easter
import warnings
warnings.filterwarnings('ignore')

SP = Path(__file__).parent
# exposure objects (expo_l, city_l, days, k_c, vuln_c, COMUNAS, ROOT) from the spatial-validation setup
exec(open(SP / 'val_spatial.py', encoding='utf-8').read().split('# ── long panel ──')[0])

# ── emergency visits ──
fp = SP / 'val_urgencias.parquet'
if not fp.exists():
    raw = {}
    for y in [2018, 2019, 2022, 2023, 2024, 2025]:
        parts = []
        for ch in pd.read_csv(ROOT / 'data' / 'egresos' / f'AtencionesUrgencia{y}.csv', encoding='latin-1', sep=';',
                              chunksize=1_000_000, low_memory=False):
            ch = ch[ch.GLOSATIPOESTABLECIMIENTO.isin(['SAPU', 'SAR', 'SUR']) & ch.IdCausa.isin([1, 12])]
            keep = ['IdEstablecimiento', 'IdCausa', 'Total', 'De_65_y_mas', 'fecha'] + (['CodigoComuna'] if 'CodigoComuna' in ch else [])
            parts.append(ch[keep])
        df = pd.concat(parts)
        df['IdEstablecimiento'] = df.IdEstablecimiento.astype(str).str.strip()
        raw[y] = df
    idmap = pd.concat([raw[y][['IdEstablecimiento', 'CodigoComuna']] for y in [2023, 2024, 2025]]).drop_duplicates('IdEstablecimiento')
    idmap = idmap.set_index('IdEstablecimiento').CodigoComuna
    frames = []
    for y, df in raw.items():
        if 'CodigoComuna' not in df:
            df['CodigoComuna'] = df.IdEstablecimiento.map(idmap)
            un = df[df.IdCausa == 1]
            print(f'{y}: atenciones 65+ en SAPU/SAR/SUR sin comuna (establecimientos no presentes 2023–25), a nivel país: '
                  f'{100 * un.loc[un.CodigoComuna.isna(), "De_65_y_mas"].sum() / un.De_65_y_mas.sum():.1f}%')
        frames.append(df[df.CodigoComuna.isin(COMUNAS)])
    u = pd.concat(frames)
    u['fecha'] = pd.to_datetime(u.fecha, dayfirst=True)
    u = u.groupby(['CodigoComuna', 'fecha', 'IdCausa'])[['Total', 'De_65_y_mas']].sum().reset_index()
    u.to_parquet(fp)
u = pd.read_parquet(fp)
wide = u.pivot_table(index=['CodigoComuna', 'fecha'], columns='IdCausa', values=['Total', 'De_65_y_mas'], aggfunc='sum')
wide.columns = [f'{a}_{b}' for a, b in wide.columns]
wide = wide.reset_index().rename(columns={'CodigoComuna': 'c', 'De_65_y_mas_1': 'y65', 'De_65_y_mas_12': 'y65_circ', 'Total_1': 'tot'})
print('comunas con SAPU/SAR/SUR:', wide.c.nunique(), '| sin:', sorted(set(COMUNAS) - set(wide.c.unique())))

P = wide[wide.fecha.isin(days)].copy()
P['season'] = np.where(P.fecha.dt.month >= 11, P.fecha.dt.year + 1, P.fecha.dt.year)
med = P.groupby(['c', 'season']).tot.transform('median')
P['gap'] = P.tot < 0.3 * med
print(f'días-comuna: {len(P):,}, excluidos por datos faltantes: {P.gap.sum():,}')
gap_days = set(P.loc[P.gap, 'fecha'])
P = P[~P.gap].copy()
hol = set()
for yy in range(2017, 2027):
    hol |= {pd.Timestamp(yy, 12, 8), pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}


def add_cols(D):
    D['dos'] = (D.fecha - pd.to_datetime((D.season - 1).astype(str) + '-11-01')).dt.days
    D['dow'] = D.fecha.dt.dayofweek
    D['hol'] = D.fecha.isin(hol).astype(int)
    D['T_max_l02'] = v['T_max'].reindex(full_idx).rolling(3, min_periods=3).mean().loc[D.fecha].values
    D['idx_city'] = city_l.loc[D.fecha].values
    return D


P = add_cols(P)
P['idx_c'] = [expo_l.at[t, c] for t, c in zip(P.fecha, P.c)]
P['k'] = k_c.loc[P.c].values; P['vuln'] = vuln_c.loc[P.c].values
P['k_z'] = (P.k - k_c.mean()) / k_c.std(); P['vuln_z'] = (P.vuln - vuln_c.mean()) / vuln_c.std()
P['c'] = P.c.astype(str)
fam = sm.families.Poisson()


class PoissonFit:
    """Poisson IRLS via normal equations (same MLE as sm.GLM, low memory)."""
    def __init__(self, X, y, names=None, tol=1e-9, maxit=50):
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


def compare(D, conf, models, outcome, groups, level_by=None):
    """In-sample fits + leave-one-season-out CV. The held-out season's level (per `level_by` unit) is not estimable
    from training data, so it is refit on the held-out data (one scalar per unit, identical for all models)."""
    Xs = {k: patsy.dmatrix(conf + f, D, return_type='dataframe') for k, f in models.items()}
    y = D[outcome].values.astype(float)
    fits = {k: PoissonFit(X.values, y, list(X.columns)) for k, X in Xs.items()}
    unit = D[level_by].values if level_by else np.zeros(len(D))
    cv = {k: 0.0 for k in models}
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        for k, X in Xs.items():
            f = PoissonFit(X.values[tr], y[tr], list(X.columns))
            eta = X.values[te] @ f.params.values
            mu = np.exp(eta - eta.max())
            yt, ut = y[te], unit[te]
            for uu in np.unique(ut):
                m = ut == uu
                mu[m] *= yt[m].sum() / mu[m].sum()
            cv[k] += fam.deviance(yt, np.maximum(mu, 1e-12))
    return fits, cv


CONF_T = 'C(season) + cr(dos, df=4) + C(dow) + hol'
for outcome in ['y65', 'y65_circ']:
    # ── Test T: city-level series on days without gaps in any comuna ──
    CT = P[~P.fecha.isin(gap_days)].groupby(['fecha', 'season'])[[outcome]].sum().reset_index()
    CT = add_cols(CT)
    fits, cv = compare(CT, CONF_T, {'M0': '', 'M1': ' + cr(T_max_l02, df=3)', 'M2': ' + idx_city',
                                   'M3': ' + cr(T_max_l02, df=3) + idx_city'}, outcome, CT.season.values)
    b, se = fits['M2'].params['idx_city'], fits['M2'].bse['idx_city']
    F = (fits['M1'].deviance - fits['M3'].deviance) / fits['M3'].scale
    print(f'\n===== TEST T ({outcome}) | {len(CT)} días, {CT.season.nunique()} temporadas, media {CT[outcome].mean():.0f}/día =====')
    print(f'RR por 10 unidades del índice = {np.exp(10*b):.4f} [{np.exp(10*(b-1.96*se)):.4f}, {np.exp(10*(b+1.96*se)):.4f}] p={fits["M2"].pvalues["idx_city"]:.2g}')
    print(f'F (índice sobre spline T_max) = {F:.2f}, p = {stats.f.sf(F, 1, fits["M3"].df_resid):.3g}; dispersión={fits["M3"].scale:.2f}')
    for k in fits:
        print(f'   {k}: mejora vs M0 en muestra {fits["M0"].deviance - fits[k].deviance:8.1f} | LOSO-CV {cv["M0"] - cv[k]:8.1f}')

    # ── Test A: panel ──
    CONF_A = 'C(c):C(season) + C(c):cr(dos, df=4) + C(dow) + hol'
    A = {'A1': ' + idx_city', 'A2': ' + idx_c', 'A3': ' + idx_city + idx_city:vuln_z',
         'A4': ' + idx_city + idx_city:vuln_z + idx_city:k_z'}
    fa, cva = compare(P, CONF_A, A, outcome, P.season.values, level_by='c')
    print(f'\n===== TEST A ({outcome}) | panel {len(P):,} días-comuna, {P.c.nunique()} comunas =====')
    for k in A:
        print(f'{k}: desviación={fa[k].deviance:,.1f} LOSO-CV={cva[k]:,.1f} dispersión={fa[k].scale:.2f}')
    print(f'A2 - A1 (negativo = la exposición espacial ajusta mejor): en muestra {fa["A2"].deviance - fa["A1"].deviance:+.1f} '
          f'| CV {cva["A2"] - cva["A1"]:+.1f}')
    for k in ['A3', 'A4']:
        for term in [t for t in fa[k].params.index if t.startswith('idx_city:')]:
            print(f'{k} {term}: coef={fa[k].params[term]:.5f} se={fa[k].bse[term]:.5f} p={fa[k].pvalues[term]:.3g}')

    # ── Test B ──
    rows = []
    for c, g in P.groupby('c'):
        X = patsy.dmatrix('C(season) + cr(dos, df=4) + C(dow) + hol + idx_city', g, return_type='dataframe')
        f = sm.GLM(g[outcome].values, X, family=fam).fit(scale='X2')
        rows.append(dict(c=int(float(c)), b=10 * f.params['idx_city'], se=10 * f.bse['idx_city'], n=g[outcome].sum()))
    B = pd.DataFrame(rows).set_index('c'); B['k'] = k_c.loc[B.index]; B['vuln'] = vuln_c.loc[B.index]
    print(f'\n===== TEST B ({outcome}) | log RR por 10 unidades de índice_ciudad por comuna =====')
    for form in [['k'], ['vuln'], ['k', 'vuln']]:
        Xm = sm.add_constant((B[form] - B[form].mean()) / B[form].std())
        m = sm.WLS(B.b, Xm, weights=1 / B.se**2).fit()
        print(f'{"+".join(form):7s} R2={m.rsquared:.2f} | ' + ' | '.join(
            f'{t}: {m.params[t]:+.4f} [{m.conf_int().loc[t, 0]:+.4f}, {m.conf_int().loc[t, 1]:+.4f}] p={m.pvalues[t]:.3f}' for t in form))
    print('corr b~k:', round(np.corrcoef(B.b, B.k)[0, 1], 2), '| b~vuln:', round(np.corrcoef(B.b, B.vuln)[0, 1], 2))
    B.to_csv(SP / f'val_urgencias_comunas_{outcome}.csv')
