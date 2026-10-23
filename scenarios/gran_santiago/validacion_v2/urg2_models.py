# -*- coding: utf-8 -*-
"""Emergency visits v2 — exactly as fixed in protocolo_urgencias_v2.md."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from dateutil.easter import easter
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
OUTC = {1: 'total', 12: 'circulatorio', 2: 'respiratorio', 18: 'traumatismos'}
fam = sm.families.Poisson()

# ── outcome ──
U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)   # enmienda 1: asignación por nombre
U = U[U.comuna_m.isin(COMUNAS) & U.idcausa.isin(list(OUTC))].copy()
U['c'] = U.comuna_m.astype(int)
W = U.groupby(['c', 'fecha', 'idcausa']).m65.sum().unstack().rename(columns=OUTC).fillna(0).reset_index()

# ── exposure ──
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load', 'T_max', 'wbgt_sun_max']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
vuln_c = manz.groupby('CUT').apply(lambda x: np.average(x.vuln_group == 'alta', weights=x.n_edad_60_mas + 1e-9))
ec = E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c
city = E.groupby('fecha').heat_load.sum() / am_c.sum()
wx = E.groupby('fecha')[['T_max', 'wbgt_sun_max']].first()
cal = pd.date_range(city.index.min(), city.index.max())
roll = lambda x: x.reindex(cal).rolling(3, min_periods=3).mean()
ec_l, city_l, wx_l = roll(ec), roll(city), roll(wx)

# ── days, gaps ──
W['season'] = np.where(W.fecha.dt.month >= 11, W.fecha.dt.year + 1, W.fecha.dt.year)
W = W[W.fecha.dt.month.isin([11, 12, 1, 2, 3]) & ~W.fecha.dt.year.isin([2020, 2021, 2022]) & (W.season >= 2011) & W.fecha.isin(city_l.dropna().index)]
med = W.groupby(['c', 'season'])['total'].transform('median')
W['gap'] = W['total'] < 0.3 * med
gap_days = set(W.loc[W.gap, 'fecha'])
print(f'días-comuna {len(W):,}; excluidos por faltantes {int(W.gap.sum())}; comunas {W.c.nunique()}; temporadas {sorted(W.season.unique())}')
W = W[~W.gap].copy()
hol = set()
for yy in range(2009, 2027):
    hol |= {pd.Timestamp(yy, 12, 8), pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}


def add(D):
    D['dos'] = (D.fecha - pd.to_datetime((D.season - 1).astype(str) + '-11-01')).dt.days
    D['dow'] = D.fecha.dt.dayofweek
    D['hol'] = D.fecha.isin(hol).astype(int)
    D['idx_city'] = city_l.reindex(D.fecha).values
    D['T_max_l02'] = wx_l.T_max.reindex(D.fecha).values
    D['wbgt_l02'] = wx_l.wbgt_sun_max.reindex(D.fecha).values
    return D


class PoissonFit:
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


def compare(D, conf, models, outcome, level_by=None):
    Xs = {k: patsy.dmatrix(conf + f, D, return_type='dataframe') for k, f in models.items()}
    y = D[outcome].values.astype(float)
    fits = {k: PoissonFit(X.values, y, list(X.columns)) for k, X in Xs.items()}
    unit = D[level_by].values if level_by else np.zeros(len(D))
    groups = D.season.values
    cv = {k: 0.0 for k in models}
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        for k, X in Xs.items():
            f = PoissonFit(X.values[tr], y[tr], list(X.columns))
            eta = X.values[te] @ f.params.values; mu = np.exp(eta - eta.max())
            yt, ut = y[te], unit[te]
            for uu in np.unique(ut):
                m = ut == uu
                mu[m] *= yt[m].sum() / mu[m].sum()
            cv[k] += fam.deviance(yt, np.maximum(mu, 1e-12))
    return fits, cv


tests, lines = [], []
CT = W[~W.fecha.isin(gap_days)].groupby(['fecha', 'season'])[list(OUTC.values())].sum().reset_index()
CT = add(CT).dropna(subset=['idx_city', 'T_max_l02'])
for oc in OUTC.values():
    fits, cv = compare(CT, 'C(season) + cr(dos, df=4) + C(dow) + hol',
                       {'M0': '', 'M1': ' + cr(T_max_l02, df=3)', 'M2': ' + idx_city', 'M3': ' + cr(T_max_l02, df=3) + idx_city',
                        'M4': ' + cr(wbgt_l02, df=3)'}, oc)
    b, se = fits['M2'].params['idx_city'], fits['M2'].bse['idx_city']
    iqr = np.subtract(*np.percentile(CT.idx_city, [75, 25]))
    F31 = (fits['M1'].deviance - fits['M3'].deviance) / fits['M3'].scale; p31 = stats.f.sf(F31, 1, fits['M3'].df_resid)
    F10 = (fits['M0'].deviance - fits['M1'].deviance) / 3 / fits['M1'].scale; p10 = stats.f.sf(F10, 3, fits['M1'].df_resid)
    lines.append(f'[T] {oc:13s} n días {len(CT)} media {CT[oc].mean():.0f}/día | RR_IQR índice {np.exp(b*iqr):.3f} [{np.exp((b-1.96*se)*iqr):.3f}, {np.exp((b+1.96*se)*iqr):.3f}] '
                 f'| ¿T_max asociada? p={p10:.3g} | F(M3 vs M1) p={p31:.3g} | CV vs M0: M1 {cv["M0"]-cv["M1"]:.1f} M2 {cv["M0"]-cv["M2"]:.1f} '
                 f'M3 {cv["M0"]-cv["M3"]:.1f} M4 {cv["M0"]-cv["M4"]:.1f} | dispersión {fits["M3"].scale:.1f}')
    print(lines[-1], flush=True)
    if oc == 'total':
        crit = dict(C1=np.exp((b - 1.96 * se) * iqr) > 1, C2=(cv['M0'] - cv['M2']) >= (cv['M0'] - cv['M1']), C3=p31 < 0.05,
                    requisito=(p10 < 0.05) or (b > 0 and np.exp((b - 1.96 * se) * iqr) > 1))
        lines.append(f'    CRITERIOS total: {crit}'); print(lines[-1])
    else:
        tests.append(dict(prueba='T C3', desenlace=oc, p=p31))

# ── spatial panel ──
P = add(W.copy())
P['idx_c'] = [ec_l.at[t, c] if c in ec_l.columns else np.nan for t, c in zip(P.fecha, P.c)]
P = P.dropna(subset=['idx_c', 'idx_city'])
days = pd.Index(sorted(P.fecha.unique()))
hot = days[city_l.loc[days] >= city_l.loc[days].quantile(0.9)]
cs = sorted(P.c.unique())
k_c = (ec_l.loc[hot, cs].mean() / city_l.loc[hot].mean())
vz = (vuln_c.reindex(cs) - vuln_c.reindex(cs).mean()) / vuln_c.reindex(cs).std()
P['k_z'] = ((k_c - k_c.mean()) / k_c.std()).reindex(P.c).values
P['vuln_z'] = vz.reindex(P.c).values
sc = P.idx_city.std(); P['idx_city'] /= sc; P['idx_c'] /= sc
P['c'] = P.c.astype(str)
CONF_A = 'C(c):C(season) + C(c):cr(dos, df=4) + C(dow) + hol'
A = {'A1': ' + idx_city', 'A2': ' + idx_c', 'A3': ' + idx_city + idx_city:vuln_z', 'A4': ' + idx_city + idx_city:vuln_z + idx_city:k_z'}
for oc in OUTC.values():
    fa, cva = compare(P, CONF_A, A, oc, level_by='c')
    dA, dCV = fa['A2'].deviance - fa['A1'].deviance, cva['A2'] - cva['A1']
    kz, pk = fa['A4'].params['idx_city:k_z'], fa['A4'].pvalues['idx_city:k_z']
    lines.append(f'[A] {oc:13s} comunas {P.c.nunique()} | A2−A1 en muestra {dA:+.1f}, fuera {dCV:+.1f} | k_z {kz:+.4f} (p {pk:.3g}) | '
                 f'vuln_z(A3) {fa["A3"].params["idx_city:vuln_z"]:+.4f} (p {fa["A3"].pvalues["idx_city:vuln_z"]:.3g}) | dispersión {fa["A1"].scale:.2f}')
    print(lines[-1], flush=True)
    if oc == 'total':
        lines.append(f'    CRITERIOS espacial total: A2 mejor que A1 (ambos) = {dA < 0 and dCV < 0} | k_z>0 y p<0,05 = {kz > 0 and pk < 0.05}'); print(lines[-1])
    else:
        tests.append(dict(prueba='A k_z', desenlace=oc, p=pk if kz > 0 else 1 - pk / 2))
        tests.append(dict(prueba='A A2<A1 (fuera de muestra)', desenlace=oc, p=np.nan, nota=f'{dCV:+.1f}'))
R = pd.DataFrame(tests)
ok = R.p.notna()
R.loc[ok, 'p_BH'] = multipletests(R.loc[ok, 'p'], method='fdr_bh')[1]
print(R.to_string(index=False))
(V / 'resultados_urgencias_v2.txt').write_text('\n'.join(lines) + '\n\n' + R.to_string(index=False), encoding='utf-8')
