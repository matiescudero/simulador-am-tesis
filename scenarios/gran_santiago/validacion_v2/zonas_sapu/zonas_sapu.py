# -*- coding: utf-8 -*-
"""Pre-check (protocolo_zonas_sapu.md): does the simulated burden vary between SAPU/SAR/SUR catchment areas more than
between municipalities, and would a catchment-level spatial test have power? No heat–visit association is estimated:
health data enter only through a null quasi-Poisson model (counts and dispersion) to get the expected standard errors."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import patsy
import statsmodels.api as sm
from scipy import stats
from scipy.spatial import cKDTree
from dateutil.easter import easter
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
OUT = V / 'zonas_sapu'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
MEAN_B = {'total': 0.0067, 'trauma': 0.0383}           # mean slope per SD of the city index (heterogeneidad.txt)
rng = np.random.default_rng(2026)
lines = []
def say(s=''):
    lines.append(s); print(s, flush=True)

# ── 1. sites: link urgency ids to coordinates ──
# ids whose code changed and are absent from COD_ANT/COD_VIG: coordinates looked up by name in the same layer
MANUAL = {'10-815': (-33.439204, -70.709532), '10-830': (-33.417692, -70.74122), '10-835': (-33.41956, -70.75083),
          '10-850': (-33.43739, -70.75067), '10-851': (-33.442413, -70.764867), '10-852': (-33.458104, -70.761149),
          '10-906': (-33.458104, -70.761149), '12-820': (-33.4647652, -70.5895234), '12-903': (-33.44280113, -70.54280334)}
G = gpd.read_file(ROOT / 'data/raw/establecimientos_minsal/ESTABLECIMIENTOS_12062026_DES.shp')
G = G[G.COD_REG == '13']
U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)
U = U[U.comuna_m.isin(COMUNAS) & U.idcausa.isin([1, 18])]
U['season'] = np.where(U.fecha.dt.month >= 11, U.fecha.dt.year + 1, U.fecha.dt.year)
U = U[U.fecha.dt.month.isin([11, 12, 1, 2, 3]) & (U.season >= 2011) & ~U.fecha.dt.year.isin([2020, 2021, 2022])]
ids = U.groupby('id').agg(nombre=('nombre', 'last'), tipo=('tipo', 'last'), c=('comuna_m', 'first')).reset_index()
by_ant = G.dropna(subset=['COD_ANT']).drop_duplicates('COD_ANT').set_index('COD_ANT')[['LATITUD', 'LONGITUD']]
by_vig = G.dropna(subset=['COD_VIG']).assign(v=lambda d: d.COD_VIG.astype('int64').astype(str)).drop_duplicates('v').set_index('v')[['LATITUD', 'LONGITUD']]
def coords(i):
    if i in by_ant.index: return tuple(by_ant.loc[i]), 'COD_ANT'
    if i in by_vig.index: return tuple(by_vig.loc[i]), 'COD_VIG'
    if i in MANUAL: return MANUAL[i], 'nombre'
    return (np.nan, np.nan), 'sin enlace'
cc = ids.id.map(coords)
ids['lat'], ids['lon'], ids['enlace'] = [c[0][0] for c in cc], [c[0][1] for c in cc], [c[1] for c in cc]
say(f'ids de urgencia en GS (2011–2026 verano): {len(ids)} | enlace: {ids.enlace.value_counts().to_dict()}')
say('sin enlace (excluidos): ' + '; '.join(ids[ids.enlace == 'sin enlace'].apply(lambda r: f'{r.id} {r.nombre}', axis=1)))
ids = ids.dropna(subset=['lat'])
pts = gpd.GeoSeries(gpd.points_from_xy(ids.lon, ids.lat), crs=4326).to_crs(32719)
ids['x'], ids['y'] = pts.x.values, pts.y.values
# sites = physical points: ids within 150 m share a site
site = -np.ones(len(ids), int); tree = cKDTree(ids[['x', 'y']].values)
for i in range(len(ids)):
    if site[i] < 0:
        site[tree.query_ball_point(ids[['x', 'y']].values[i], 150)] = i
ids['site'] = site
U = U.merge(ids[['id', 'site']], on='id')
ns = U.groupby('site').season.nunique()
keep = ns[ns >= 4].index
S = ids[ids.site.isin(keep)].groupby('site').agg(x=('x', 'mean'), y=('y', 'mean'), c=('c', 'first'), tipo=('tipo', 'last'),
                                                 nombre=('nombre', 'last'), n_ids=('id', 'size')).reset_index()
say(f'sitios físicos: {ids.site.nunique()} | con ≥ 4 temporadas (incluidos): {len(S)} | por tipo {S.tipo.value_counts().to_dict()}')

# ── 2. simulated burden per walker, manzanas, catchments ──
w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet', columns=['agent_id', 'MANZENT'])
H = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / 'scenarios/gran_santiago/mitigacion/arbolado/entrenamiento/*.parquet')))])
w['hl'] = H.groupby('agent_id').heat_load.mean().reindex(w.agent_id).values
M = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group', 'geometry'])
M['CUT'] = (M.MANZENT.astype('int64') // 10**9).astype(int)
rp = M.geometry.representative_point(); M['x'], M['y'] = rp.x.values, rp.y.values
M['hl'] = w.groupby('MANZENT').hl.sum().reindex(M.MANZENT).fillna(0).values
M['alta'] = (M.vuln_group == 'alta').astype(float)
M = pd.DataFrame(M.drop(columns='geometry'))
M['a_near'] = S.site.values[cKDTree(S[['x', 'y']].values).query(M[['x', 'y']].values)[1]]
M['a_com'] = M.a_near
for c, g in M.groupby('CUT'):
    sc = S[S.c == c]
    if len(sc):
        M.loc[g.index, 'a_com'] = sc.site.values[cKDTree(sc[['x', 'y']].values).query(g[['x', 'y']].values)[1]]
city = M.hl.sum() / M.n_edad_60_mas.sum()

def kdf(col):
    a = M.groupby(col).agg(hl=('hl', 'sum'), am=('n_edad_60_mas', 'sum'))
    a['k'] = a.hl / a.am / city
    a['vuln'] = M.assign(v=M.alta * M.n_edad_60_mas).groupby(col).v.sum() / a.am
    if col == 'CUT':
        a['c_main'] = a.index
    else:
        a['c_main'] = M.groupby([col, 'CUT']).n_edad_60_mas.sum().reset_index().sort_values('n_edad_60_mas').drop_duplicates(col, keep='last').set_index(col).CUT
    return a
def wsd(x, wt):
    m = np.average(x, weights=wt); return np.sqrt(np.average((x - m) ** 2, weights=wt))
def within_share(a):
    lk = np.log(a.k); mu = np.average(lk, weights=a.am)
    cm = (a.assign(lk=lk, wl=lk * a.am).groupby('c_main').wl.sum() / a.groupby('c_main').am.sum()).reindex(a.c_main).values
    return 1 - np.average((cm - mu) ** 2, weights=a.am) / np.average((lk - mu) ** 2, weights=a.am)
def reliability(col):
    half = rng.random(len(w)) < 0.5
    r = []
    for h in (half, ~half):
        s = w[h].groupby('MANZENT').hl.sum().reindex(M.MANZENT).fillna(0).values
        a = pd.DataFrame({'a': M[col].values, 'hl': s, 'am': M.n_edad_60_mas.values / 2}).groupby('a').sum()
        r.append(np.log(a.hl / a.am))
    rr = np.corrcoef(r[0], r[1])[0, 1]
    return 2 * rr / (1 + rr)

K_c = kdf('CUT')
mes = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
am_c = M.groupby('CUT').n_edad_60_mas.sum()
cal = pd.date_range(mes.fecha.min(), mes.fecha.max())
city_l = (mes.groupby('fecha').heat_load.sum() / am_c.sum()).reindex(cal).rolling(3, min_periods=3).mean()
ec_l = (mes.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c).reindex(cal).rolling(3, min_periods=3).mean()
say(f'\nCONTROL: corr(k comunal de las 18 corridas, k_c validación v2) se calcula abajo con los días calurosos del período')

# ── 3. daily counts per site and per comuna; expected SE of the slope from a null model ──
D = U.groupby(['site', 'fecha', 'idcausa']).m65.sum().unstack().rename(columns={1: 'total', 18: 'trauma'}).fillna(0).reset_index()
D = D[D.site.isin(S.site)]
D['season'] = np.where(D.fecha.dt.month >= 11, D.fecha.dt.year + 1, D.fecha.dt.year)
D = D[D.fecha.isin(city_l.dropna().index)]
D = D[D.total >= 0.3 * D.groupby(['site', 'season']).total.transform('median')]
days = pd.Index(sorted(D.fecha.unique()))
hot = days[city_l.loc[days] >= city_l.loc[days].quantile(0.9)]
k_val = ec_l.loc[hot].mean() / city_l.loc[hot].mean()
say(f'CONTROL: corr(log k comunal 18 corridas, log k_c validación v2) = {np.corrcoef(np.log(K_c.k), np.log(k_val.reindex(K_c.index)))[0, 1]:.2f}')
sd = city_l.loc[days].std()
hol = set()
for yy in range(2009, 2027):
    hol |= {pd.Timestamp(yy, 12, 8), pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}

def expected_se(g, oc):
    """SE of the idx coefficient implied by the null quasi-Poisson model (Fisher information, idx never fitted)."""
    g = g.copy()
    g['idx'] = city_l.reindex(g.fecha).values / sd
    g['dos'] = (g.fecha - pd.to_datetime((g.season - 1).astype(str) + '-11-01')).dt.days
    g['dow'] = g.fecha.dt.dayofweek; g['hol'] = g.fecha.isin(hol).astype(int)
    if g[oc].sum() < 200:
        return np.nan
    Z = patsy.dmatrix('C(season) + cr(dos, df=4) + C(dow) + hol', g, return_type='dataframe').values
    try:
        f = sm.GLM(g[oc].values, Z, family=sm.families.Poisson()).fit(scale='X2')
    except Exception:
        return np.nan
    mu, x = f.mu, g.idx.values
    ZW = Z * mu[:, None]
    info = x @ (mu * x) - (x @ ZW) @ np.linalg.lstsq(Z.T @ ZW, ZW.T @ x, rcond=None)[0]
    return np.sqrt(f.scale / info) if info > 0 else np.nan

def power(k, se, mean_b, nsim=2000):
    k, se = np.asarray(k, float), np.asarray(se, float)
    b_true = mean_b * k / k.mean()
    w_ = 1 / se ** 2; X = np.column_stack([np.ones_like(k), k])
    hq = hm = 0
    for _ in range(nsim):
        b = b_true + rng.normal(0, se)
        m0 = np.average(b, weights=w_); Q = np.sum(w_ * (b - m0) ** 2)
        hq += stats.chi2.sf(Q, len(b) - 1) < 0.05
        XtW = X.T * w_; beta = np.linalg.solve(XtW @ X, XtW @ b); cov = np.linalg.inv(XtW @ X)
        hm += beta[1] / np.sqrt(cov[1, 1]) > stats.norm.ppf(0.95)
    return hq / nsim, hm / nsim

# per-comuna series (sites aggregated by their comuna, as in heterogeneidad.py)
Dc = D.merge(S[['site', 'c']], on='site').groupby(['c', 'fecha', 'season'])[['total', 'trauma']].sum().reset_index()

# ── 4. report ──
res = []
for label, col in [('Áreas SAPU (más cercano)', 'a_near'), ('Áreas SAPU (más cercano dentro de la comuna)', 'a_com')]:
    A = kdf(col)
    A = A[A.am >= 500]
    say(f'\n===== {label}: {len(A)} áreas (≥ 500 AM) =====')
    sd_a, sd_c = wsd(np.log(A.k), A.am), wsd(np.log(K_c.k), K_c.am)
    ws = within_share(A); rel = reliability(col)
    say(f'k por área: min {A.k.min():.2f} | p10 {A.k.quantile(.1):.2f} | mediana {A.k.median():.2f} | p90 {A.k.quantile(.9):.2f} | max {A.k.max():.2f}')
    say(f'DE log k: áreas {sd_a:.3f} vs comunas {sd_c:.3f} → razón {sd_a / sd_c:.2f}')
    say(f'varianza de log k entre áreas que queda dentro de comunas: {ws:.0%}')
    say(f'confiabilidad (mitades, Spearman-Brown): {rel:.3f}')
    say(f'corr(log k, % AM en vulnerabilidad alta): áreas {np.corrcoef(np.log(A.k), A.vuln)[0, 1]:+.2f} | comunas {np.corrcoef(np.log(K_c.k), K_c.vuln)[0, 1]:+.2f}')
    c1 = (sd_a / sd_c >= 1.5) and (ws >= 0.30) and (rel >= 0.8)
    say(f'C1 (información nueva): {"SÍ" if c1 else "NO"}')
    for oc in ('total', 'trauma'):
        se = pd.Series({s: expected_se(g, oc) for s, g in D.groupby('site')}).reindex(A.index).dropna()
        pq, pm = power(A.k.reindex(se.index), se, MEAN_B[oc])
        say(f'  {oc}: {len(se)} áreas | EE mediano de la pendiente {se.median():.4f} (pendiente media {MEAN_B[oc]}) | poder Q {pq:.0%} | poder meta-regresión sobre k {pm:.0%}')
        res.append(dict(unidad=label, desenlace=oc, n=len(se), se_med=se.median(), poder_Q=pq, poder_MR=pm, sd_ratio=sd_a / sd_c, within=ws, rel=rel))
    A.to_csv(OUT / f'k_{col}.csv')
say('\n===== Referencia: 34 comunas (mismo cálculo) =====')
for oc in ('total', 'trauma'):
    se = pd.Series({c: expected_se(g, oc) for c, g in Dc.groupby('c')}).dropna()
    pq, pm = power(K_c.k.reindex(se.index), se, MEAN_B[oc])
    say(f'  {oc}: {len(se)} comunas | EE mediano {se.median():.4f} | poder Q {pq:.0%} | poder meta-regresión sobre k {pm:.0%}')
    res.append(dict(unidad='Comunas', desenlace=oc, n=len(se), se_med=se.median(), poder_Q=pq, poder_MR=pm))
best = max(r['poder_MR'] for r in res if r['unidad'].startswith('Áreas'))
say(f'\nC2 (poder meta-regresión ≥ 50% en algún desenlace, áreas): {"SÍ" if best >= 0.5 else "NO"} (máximo {best:.0%})')
pd.DataFrame(res).to_csv(OUT / 'zonas_sapu_resumen.csv', index=False)
(OUT / 'zonas_sapu_resultados.txt').write_text('\n'.join(lines), encoding='utf-8')

# ── 5. map ──
A = kdf('a_near'); M['k_area'] = A.k.reindex(M.a_near).values
fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
for ax, col, t in [(axs[0], K_c.k.reindex(M.CUT).values, 'k por comuna (34)'), (axs[1], M.k_area.values, f'k por área SAPU/SAR ({len(S)})')]:
    sc = ax.scatter(M.x, M.y, c=col, s=0.3, cmap='RdYlBu_r', vmin=0.6, vmax=1.4, rasterized=True)
    ax.set_aspect('equal'); ax.set_axis_off(); ax.set_title(t, fontsize=10)
axs[1].scatter(S.x, S.y, s=8, c='k', marker='^')
fig.colorbar(sc, ax=axs, shrink=0.6, label='carga simulada per cápita / ciudad')
fig.savefig(OUT / 'mapa_k_comunas_vs_areas.png', dpi=150, bbox_inches='tight')
print('ok')
