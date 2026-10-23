# -*- coding: utf-8 -*-
"""Heat-attributable deaths by municipality and dialogue with the simulator (protocolo_muertes_calor.md, fixed 22-oct-2026).
Relative heat effect from all 28 summers (1997–2026 without 2020–22); attributable deaths and rates over the recent summers
2015–2026 (9 summers), so that the Census-2024 denominators match. Tests A–C as fixed in the protocol."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import statsmodels.api as sm
from scipy import stats
from dateutil.easter import easter
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
OUT = V / 'muertes_calor'
MX = V / 'mapas_exceso'
src = (MX / 'atlas_deis.py').read_text(encoding='utf-8').split("rows, ficha = [], []")[0]
ns = {'__file__': str(MX / 'atlas_deis.py')}; exec(compile(src, 'atlas_deis_head', 'exec'), ns)
NAMES, N, t3, summer, com, manz = ns['NAMES'], ns['N'], ns['t3'], ns['summer'], ns['com'], ns['manz']
COMUNAS = list(NAMES); AGES = ['60-74', '75-84', '85+']
T0, LAPSE, ZREF, RECENT = 25.5, 0.0065, 583.0, 2015
SECT = {'Oriente': [13132, 13114, 13115, 13123, 13113, 13120], 'Centro': [13101, 13106, 13108, 13127, 13126],
        'Norte': [13104, 13107, 13125, 13128], 'Poniente': [13124, 13103, 13117, 13119, 13102],
        'Sur': [13121, 13130, 13129, 13109, 13105, 13116, 13111, 13131, 13112, 13401], 'Suroriente': [13118, 13122, 13110, 13201]}
SEC_OF = {c: k for k, cs in SECT.items() for c in cs}
pop = pd.read_csv(MX / 'poblacion_60mas_edad_comuna_censo2024.csv', index_col='c')[AGES]
w_pop = pop.sum() / pop.sum().sum()
N = N.assign(g=pd.cut(N.edad, [60, 75, 85, 200], right=False, labels=AGES).astype(str))
rng = np.random.default_rng(2210)
L = []
def say(s=''):
    L.append(s); print(s, flush=True)

# ── design ──
DAYS = summer(pd.date_range('1996-11-01', N.fecha.max()))
hol = set()
for yy in range(1996, 2027):
    hol |= {pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}
def design(days):
    b = pd.DataFrame({'season': np.where(days.month >= 11, days.year + 1, days.year), 'month': days.month, 'dow': days.dayofweek}, index=days)
    Z = pd.get_dummies(b.astype(str), drop_first=True).astype(float); Z.insert(0, 'const', 1.0); Z['hol'] = days.isin(hol).astype(float)
    return Z.values, b.season.values
SEASON = np.where(DAYS.month >= 11, DAYS.year + 1, DAYS.year)
REC = SEASON >= RECENT
N_REC = REC.sum() / 151                     # summer-equivalents (2020–22 removal leaves two partial summers)
T3 = t3.reindex(DAYS).values


def fit(df, days=DAYS, tvec=None, ages=AGES):
    """GLM per municipality × age band. tvec: dict c → temperature series (default: city T3)."""
    Z, _ = design(days)
    sel = np.isin(DAYS, days)
    rows = []
    for g in ages:
        sub = df if g == 'all' else df[df.g == g]
        Y = sub.groupby(['fecha', 'c']).size().unstack().reindex(index=DAYS, columns=COMUNAS).fillna(0)
        for c in COMUNAS:
            tt = (tvec[c] if tvec is not None else T3)
            h = np.maximum(0, tt - T0)
            f = sm.GLM(Y[c].values[sel], np.column_stack([Z, h[sel]]), family=sm.families.Poisson()).fit(scale='X2')
            rows.append(dict(c=c, g=g, b=f.params[-1], se=f.bse[-1], dev=f.deviance, y=Y[c].values, h=h))
    return pd.DataFrame(rows)


def eb(R):
    for g, s in R.groupby('g'):
        w = 1 / s.se ** 2; mu = np.sum(w * s.b) / w.sum(); Q = np.sum(w * (s.b - mu) ** 2)
        tau2 = max(0.0, (Q - (len(s) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        k = tau2 / (tau2 + s.se ** 2)
        R.loc[s.index, 'b_eb'] = mu + k * (s.b - mu)
        R.loc[s.index, 'se_eb'] = np.sqrt(k * s.se ** 2 + (1 - k) ** 2 / w.sum())
        R.loc[s.index, 'I2'] = max(0.0, (Q - (len(s) - 1)) / Q) if Q > 0 else 0.0
    return R


def rates(R, weights=None):
    """Age-adjusted per 1,000 per summer over recent summers: heat deaths (raw, EB, with 95% CI), baseline mortality."""
    weights = w_pop if weights is None else weights
    out = {}
    for c, s in R.groupby('c'):
        acc = {k: 0.0 for k in ['raw', 'eb', 'var_raw', 'var_eb', 'base', 'n_ad']}
        for r in s.itertuples():
            y, h = r.y[REC], r.h[REC]
            p = pop.loc[c, r.g] if r.g != 'all' else pop.loc[c].sum()
            wg = weights[r.g] if r.g != 'all' else 1.0
            for key, b, se in [('raw', r.b, r.se), ('eb', r.b_eb, r.se_eb)]:
                ad = np.sum(y * (1 - np.exp(-b * h))); d = np.sum(y * h * np.exp(-b * h))
                acc[key] += wg * ad / p / N_REC * 1000; acc['var_' + key] += (wg * d * se / p / N_REC * 1000) ** 2
            acc['base'] += wg * y.sum() / p / N_REC * 1000
            acc['n_ad'] += np.sum(y * (1 - np.exp(-r.b_eb * h))) / N_REC
        out[c] = acc
    O = pd.DataFrame(out).T
    for k in ['raw', 'eb']:
        O[k + '_lo'] = O[k] - 1.96 * np.sqrt(O['var_' + k]); O[k + '_hi'] = O[k] + 1.96 * np.sqrt(O['var_' + k])
    O['rel_eb'] = 100 * (np.exp(R.assign(v=R.g.map(weights).fillna(1) * R.b_eb).groupby('c').v.sum()) - 1)
    O['rel_raw'] = 100 * (np.exp(R.assign(v=R.g.map(weights).fillna(1) * R.b).groupby('c').v.sum()) - 1)
    return O


# ════ main estimate ════
say(f'Muertes naturales 60+, residentes 34 comunas; β con {len(set(SEASON))} veranos (1997–2026 sin 2020–22); '
    f'tasas con {N_REC:.1f} veranos-equivalentes recientes ({RECENT}–2026); T0 = {T0} °C')
R = eb(fit(N))
for g in AGES:
    s = R[R.g == g]
    say(f'  {g}: efecto medio {100 * (np.exp(np.average(s.b, weights=1 / s.se ** 2)) - 1):+.2f}%/°C | I² = {100 * s.I2.iloc[0]:.0f}%')
M = rates(R)
M['comuna'] = pd.Series(NAMES)
say(f'Ciudad: {M.n_ad.sum():.0f} muertes atribuibles al calor por verano (2015–2026) | tasa ajustada mediana {M.eb.median():.2f} por 1.000 AM')
say('Tasa de muertes por calor (suavizada, ajustada por edad, por 1.000 AM 60+ por verano):')
for c, r in M.sort_values('eb', ascending=False).iterrows():
    say(f'  {r.comuna:18s} {r.eb:.2f} [{r.eb_lo:.2f}, {r.eb_hi:.2f}]  bruta {r.raw:.2f} | base {r.base:.1f} | efecto {r.rel_eb:+.2f}%/°C | {r.n_ad:.1f} muertes/verano')
say(f'Spearman tasa de calor (suav.) vs mortalidad de base: {stats.spearmanr(M.eb, M.base).correlation:.2f}')
M.drop(columns=[c for c in M.columns if c.startswith('var_')]).to_csv(OUT / 'muertes_calor_por_comuna.csv')

# ════ simulator: k_c on temperature-defined hot days ════
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
am = manz.groupby('CUT').n_edad_60_mas.sum()
cal = pd.date_range(E.fecha.min(), E.fecha.max())
city_l = (E.groupby('fecha').heat_load.sum() / am.sum()).reindex(cal).rolling(3, min_periods=3).mean()
ec_l = (E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am).reindex(cal).rolling(3, min_periods=3).mean()
d11 = DAYS[(SEASON >= 2011)]
d11 = d11[city_l.reindex(d11).notna().values]
hot = d11[t3.reindex(d11) >= t3.reindex(d11).quantile(0.90)]
k = (ec_l.loc[hot].mean() / city_l.loc[hot].mean()).reindex(COMUNAS)
M['k'] = k
say(f'\nSIMULADOR: k_c en {len(hot)} días calurosos por temperatura (2011–2026): rango {k.min():.2f}–{k.max():.2f}')
# Test A
rA = stats.spearmanr(k, M.eb)
say(f'PRUEBA A: Spearman(k, tasa de muertes por calor) = {rA.correlation:+.2f} (p = {rA.pvalue:.3f}); con la tasa bruta: {stats.spearmanr(k, M.raw).correlation:+.2f}')
# Test B
def partial(x, y, z):
    rx, ry, rz = (pd.Series(v).rank().values for v in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return np.corrcoef(ex, ey)[0, 1]
rB = partial(k.values, M.eb.values, M.base.values)
perm = np.array([partial(rng.permutation(k.values), M.eb.values, M.base.values) for _ in range(10000)])
pB = (np.sum(np.abs(perm) >= abs(rB)) + 1) / 10001
say(f'PRUEBA B: Spearman parcial(k, tasa de calor | mortalidad de base) = {rB:+.2f} (permutación p = {pB:.3f}); '
    f'Spearman(k, mortalidad de base) = {stats.spearmanr(k, M.base).correlation:+.2f}')
# Test C
import rasterio
from pyproj import Transformer
tr = Transformer.from_crs(32719, 4326, always_xy=True)
mm = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'x_rep', 'y_rep', 'n_edad_60_mas'])
mm['c'] = (mm.MANZENT.astype('int64') // 10**9).astype(int)
lon, lat = tr.transform(mm.x_rep.values, mm.y_rep.values)
with rasterio.open(ROOT / 'data/raw/srtm_gs_focal150.tif') as srcr:
    mm['z'] = [v[0] for v in srcr.sample(zip(lon, lat))]
z_res = mm.groupby('c').apply(lambda d: np.average(d.z, weights=d.n_edad_60_mas + 1e-9)).reindex(COMUNAS)
wk = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet', columns=['MANZENT', 'elev_route'])
z_route = wk.groupby((wk.MANZENT.astype('int64') // 10**9).astype(int)).elev_route.mean().reindex(COMUNAS)
say(f'PRUEBA C: altitud de residencia de los AM por comuna {z_res.min():.0f}–{z_res.max():.0f} m '
    f'(→ ajuste de temperatura {-LAPSE * (z_res.max() - ZREF):+.1f} a {-LAPSE * (z_res.min() - ZREF):+.1f} °C)')
dev0 = R.groupby('c').dev.sum()
for lab, z in [('residencia (principal)', z_res), ('rutas simuladas (secundaria)', z_route)]:
    Rc = fit(N, tvec={c: T3 - LAPSE * (z[c] - ZREF) for c in COMUNAS})
    d1 = Rc.groupby('c').dev.sum()
    better = int((d1 < dev0).sum())
    verdict = 'APORTA' if (d1.sum() < dev0.sum() and better > len(COMUNAS) / 2) else 'NO aporta'
    say(f'  {lab}: devianza total {dev0.sum():.1f} → {d1.sum():.1f} (Δ {d1.sum() - dev0.sum():+.1f}); mejora en {better}/34 comunas → {verdict}')
    if lab.startswith('residencia'):
        Rc = eb(Rc); Mc = rates(Rc)
        say(f'  con temperatura local: tasa de calor de la ciudad (suma) {Mc.n_ad.sum():.0f}/verano; Spearman con el mapa principal {stats.spearmanr(Mc.eb, M.eb).correlation:.2f}')

# ════ sensitivities ════
say('\nSENSIBILIDADES')
S = {}
for lab, df, ages in [('Muertes en la casa', N[N.lugar == 'casa'], AGES), ('Muertes 85+', N[N.g == '85+'], ['85+'])]:
    Rs = eb(fit(df, ages=ages)); Ms = rates(Rs, weights=pd.Series({'85+': 1.0}) if ages == ['85+'] else None)
    S[lab] = Ms
    say(f'  {lab}: Spearman con el mapa principal {stats.spearmanr(Ms.eb, M.eb).correlation:.2f}; I² {", ".join(f"{g} {100 * Rs[Rs.g == g].I2.iloc[0]:.0f}%" for g in ages)}')
d_late = DAYS[SEASON >= 2011]
Rl = eb(fit(N, days=d_late)); Ml = rates(Rl); S['β con 2011–2026'] = Ml
say(f'  β con 2011–2026: Spearman con el mapa principal {stats.spearmanr(Ml.eb, M.eb).correlation:.2f}')
sec = M.assign(s=M.index.map(SEC_OF))
Rsec = R.assign(s=R.c.map(SEC_OF))
lines_sec = []
for s_, cs in SECT.items():
    num = sum(w_pop[g] * sum(np.sum(r.y[REC] * (1 - np.exp(-r.b * r.h[REC]))) for r in Rsec[(Rsec.s == s_) & (Rsec.g == g)].itertuples())
              / pop.loc[cs, g].sum() for g in AGES) / N_REC * 1000
    lines_sec.append((s_, num, k.reindex(cs).mul(am.reindex(cs)).sum() / am.reindex(cs).sum()))
say('  Por sector (bruto, ajustado por edad): ' + ' | '.join(f'{s_} {v:.2f} (k {kk:.2f})' for s_, v, kk in sorted(lines_sec, key=lambda x: -x[1])))
(OUT / 'muertes_calor_resultados.txt').write_text('\n'.join(L), encoding='utf-8')
M.to_csv(OUT / 'muertes_calor_por_comuna.csv')
pd.to_pickle(dict(M=M, S=S, k=k, rA=rA.correlation, pA=rA.pvalue, rB=rB, pB=pB, sec=lines_sec), OUT / 'muertes_calor_figdata.pkl')
print('ok')
