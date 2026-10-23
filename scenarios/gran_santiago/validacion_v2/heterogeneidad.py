# -*- coding: utf-8 -*-
"""EXPLORATORY: is there between-comuna heterogeneity in the heat response at all?
For each outcome, comuna-specific slopes (log RR per 1 SD of the city index, lag 0–2, 2011–2026 summers) → random-effects
meta-analysis: Q test, I², τ (DerSimonian–Laird; 95% CI by Q-profile). Mortality: comuna × age slopes with age as a fixed
moderator (residual heterogeneity). Comparison: heterogeneity implied if slopes scaled with the simulated relative
exposure k_c (b_c = mean slope × k_c / mean k) and the probability of detecting it with these data (simulation)."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats, optimize
from dateutil.easter import easter
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
fam = sm.families.Poisson()
rng = np.random.default_rng(0)


def meta(b, se, X=None):
    """DL random-effects (meta-regression if X given). Returns Q, df, p, I², τ, τ 95% CI (Q-profile), fitted."""
    b, se = np.asarray(b, float), np.asarray(se, float)
    X = np.ones((len(b), 1)) if X is None else np.asarray(X, float)
    w = 1 / se**2
    W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ b)
    Q = float(np.sum(w * (b - X @ beta) ** 2)); df = len(b) - X.shape[1]
    P = W - W @ X @ np.linalg.solve(X.T @ W @ X, X.T @ W)
    tau2 = max(0.0, (Q - df) / np.trace(P))
    def Qgen(t2):
        wt = 1 / (se**2 + t2); Wt = np.diag(wt)
        bt = np.linalg.solve(X.T @ Wt @ X, X.T @ Wt @ b)
        return float(np.sum(wt * (b - X @ bt) ** 2))
    lo_target, hi_target = stats.chi2.ppf(0.975, df), stats.chi2.ppf(0.025, df)
    f = lambda t2, tgt: Qgen(t2) - tgt
    lo = 0.0 if Qgen(0) < lo_target else optimize.brentq(f, 0, 10, args=(lo_target,))
    hi = 0.0 if Qgen(0) < hi_target else optimize.brentq(f, 0, 10, args=(hi_target,))
    return dict(Q=Q, df=df, p=stats.chi2.sf(Q, df), I2=max(0, (Q - df) / Q) if Q > 0 else 0, tau=np.sqrt(tau2),
                tau_lo=np.sqrt(lo), tau_hi=np.sqrt(hi), beta=beta)


def implied(b, se, k, X=None, nsim=2000):
    """Heterogeneity implied by b_c ∝ k_c, and power of the Q test to detect it with these standard errors."""
    base = meta(b, se, X)['beta'] if X is not None else None
    mean_b = np.average(b, weights=1 / se**2) if X is None else None
    kk = np.asarray(k, float) / np.mean(k)
    true = (mean_b * kk) if X is None else (np.asarray(X, float) @ base) * kk
    tau_true = np.std(true - (np.average(true, weights=1 / se**2) if X is None else np.asarray(X, float) @ np.linalg.lstsq(np.asarray(X, float), true, rcond=None)[0]))
    hits = 0
    for _ in range(nsim):
        bs = true + rng.normal(0, se)
        hits += meta(bs, se, X)['p'] < 0.05
    return tau_true, hits / nsim


lines = []
def report(name, res, tau_imp, power, mean_slope):
    s = (f'{name}: pendiente media {mean_slope:+.4f} | Q={res["Q"]:.1f} (gl {res["df"]}), p={res["p"]:.3f} | I²={100*res["I2"]:.0f}% | '
         f'τ={res["tau"]:.4f} [IC95 {res["tau_lo"]:.4f}–{res["tau_hi"]:.4f}] | τ si el simulador tuviera razón: {tau_imp:.4f} | '
         f'poder para detectarlo: {100*power:.0f}%')
    lines.append(s); print(s, flush=True)


# ── mortality (comuna × age slopes, already estimated in the spatial v2 Test B) ──
B = pd.read_csv(V / 'espacial_v2_estratos_principal.csv')
X = pd.get_dummies(B.edad).astype(float).values
res = meta(B.b, B.se, X)
tau_i, pw = implied(B.b.values, B.se.values, B.k.values, X)
report('Mortalidad 60+ (comuna × edad, 102 estratos)', res, tau_i, pw, float(np.average(B.b, weights=1 / B.se**2)))

# ── emergency visits (comuna slopes) ──
U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
U = U[U.comuna_m.isin(COMUNAS) & U.idcausa.isin([1, 18])]
Wd = U.groupby([U.comuna_m.astype(int).rename('c'), 'fecha', 'idcausa']).m65.sum().unstack().rename(columns={1: 'total', 18: 'trauma'}).fillna(0).reset_index()
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
cal = pd.date_range(E.fecha.min(), E.fecha.max())
city_l = (E.groupby('fecha').heat_load.sum() / am_c.sum()).reindex(cal).rolling(3, min_periods=3).mean()
ec_l = (E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c).reindex(cal).rolling(3, min_periods=3).mean()
Wd['season'] = np.where(Wd.fecha.dt.month >= 11, Wd.fecha.dt.year + 1, Wd.fecha.dt.year)
Wd = Wd[Wd.fecha.dt.month.isin([11, 12, 1, 2, 3]) & ~Wd.fecha.dt.year.isin([2020, 2021, 2022]) & (Wd.season >= 2011) & Wd.fecha.isin(city_l.dropna().index)]
Wd = Wd[Wd.total >= 0.3 * Wd.groupby(['c', 'season']).total.transform('median')]
days = pd.Index(sorted(Wd.fecha.unique()))
hot = days[city_l.loc[days] >= city_l.loc[days].quantile(0.9)]
k_c = ec_l.loc[hot].mean() / city_l.loc[hot].mean()
sd = city_l.loc[days].std()
hol = set()
for yy in range(2009, 2027):
    hol |= {pd.Timestamp(yy, 12, 8), pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}
Wd['idx'] = city_l.reindex(Wd.fecha).values / sd
Wd['dos'] = (Wd.fecha - pd.to_datetime((Wd.season - 1).astype(str) + '-11-01')).dt.days
Wd['dow'] = Wd.fecha.dt.dayofweek; Wd['hol'] = Wd.fecha.isin(hol).astype(int)
for oc, label in [('total', 'Urgencias 65+ total (por comuna)'), ('trauma', 'Urgencias 65+ traumatismos (por comuna)')]:
    rows = []
    for c, g in Wd.groupby('c'):
        if g[oc].sum() < 200:
            continue
        X_ = patsy.dmatrix('C(season) + cr(dos, df=4) + C(dow) + hol + idx', g, return_type='dataframe')
        try:
            f = sm.GLM(g[oc].values, X_, family=fam).fit(scale='X2')
        except ValueError:
            continue
        if np.isfinite(f.bse['idx']) and f.bse['idx'] > 0:
            rows.append(dict(c=c, b=f.params['idx'], se=f.bse['idx']))
    R = pd.DataFrame(rows); R['k'] = k_c.reindex(R.c).values
    R = R.dropna()
    res = meta(R.b, R.se)
    tau_i, pw = implied(R.b.values, R.se.values, R.k.values)
    report(f'{label}, {len(R)} comunas', res, tau_i, pw, float(np.average(R.b, weights=1 / R.se**2)))
(V / 'heterogeneidad.txt').write_text('\n'.join(lines), encoding='utf-8')
