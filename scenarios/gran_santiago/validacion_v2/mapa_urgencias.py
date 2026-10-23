# -*- coding: utf-8 -*-
"""Descriptive maps by comuna (summers 2011–2026): (a) level of primary-care emergency visits 65+ per 1,000 older adults,
(b) heat response of trauma visits 65+ (% change per SD of the city index, empirical-Bayes shrunk), (c) simulated relative
exposure k_c, (d) % of older adults in high-vulnerability blocks. Plus correlations with vulnerability."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import patsy, statsmodels.api as sm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dateutil.easter import easter
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
fam = sm.families.Poisson()

U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)
U = U[U.comuna_m.isin(COMUNAS) & U.idcausa.isin([1, 18])]
Wd = U.groupby([U.comuna_m.astype(int).rename('c'), 'fecha', 'idcausa']).m65.sum().unstack().rename(columns={1: 'total', 18: 'trauma'}).fillna(0).reset_index()
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
vuln_c = manz.groupby('CUT').apply(lambda x: 100 * np.average(x.vuln_group == 'alta', weights=x.n_edad_60_mas + 1e-9))
cal = pd.date_range(E.fecha.min(), E.fecha.max())
city_l = (E.groupby('fecha').heat_load.sum() / am_c.sum()).reindex(cal).rolling(3, min_periods=3).mean()
ec_l = (E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c).reindex(cal).rolling(3, min_periods=3).mean()
Wd['season'] = np.where(Wd.fecha.dt.month >= 11, Wd.fecha.dt.year + 1, Wd.fecha.dt.year)
Wd = Wd[Wd.fecha.dt.month.isin([11, 12, 1, 2, 3]) & ~Wd.fecha.dt.year.isin([2020, 2021, 2022]) & (Wd.season >= 2011) & Wd.fecha.isin(city_l.dropna().index)]
Wd = Wd[Wd.total >= 0.3 * Wd.groupby(['c', 'season']).total.transform('median')]
days = pd.Index(sorted(Wd.fecha.unique()))
hot = days[city_l.loc[days] >= city_l.loc[days].quantile(0.9)]
k_c = ec_l.loc[hot].mean() / city_l.loc[hot].mean()
hol = set()
for yy in range(2009, 2027):
    hol |= {pd.Timestamp(yy, 12, 8), pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}
Wd['idx'] = city_l.reindex(Wd.fecha).values / city_l.loc[days].std()
Wd['dos'] = (Wd.fecha - pd.to_datetime((Wd.season - 1).astype(str) + '-11-01')).dt.days
Wd['dow'] = Wd.fecha.dt.dayofweek; Wd['hol'] = Wd.fecha.isin(hol).astype(int)

rows = []
for c, g in Wd.groupby('c'):
    r = dict(CUT=c, tasa_total=1000 * g.total.mean() / am_c[c], tasa_trauma=1000 * g.trauma.mean() / am_c[c])
    try:
        if g.trauma.sum() < 200:
            raise ValueError('pocos casos')
        X = patsy.dmatrix('C(season) + cr(dos, df=4) + C(dow) + hol + idx', g, return_type='dataframe')
        f = sm.GLM(g.trauma.values, X, family=fam).fit(scale='X2')
        r.update(b=f.params['idx'], se=f.bse['idx'])
    except ValueError:
        r.update(b=np.nan, se=np.nan)
    rows.append(r)
T = pd.DataFrame(rows).set_index('CUT')
ok = T.se.notna() & (T.se > 0)
w = 1 / T.se[ok] ** 2
mu = np.average(T.b[ok], weights=w)
Q = np.sum(w * (T.b[ok] - mu) ** 2); tau2 = max(0, (Q - (ok.sum() - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
T.loc[ok, 'b_eb'] = mu + tau2 / (tau2 + T.se[ok] ** 2) * (T.b[ok] - mu)          # empirical-Bayes shrinkage
T['resp_trauma_pct'] = 100 * (np.exp(T.b_eb) - 1)
T['k'] = k_c.reindex(T.index); T['vuln'] = vuln_c.reindex(T.index)
T.to_csv(V / 'mapa_urgencias_comunas.csv')
print('Correlación con % vulnerabilidad alta (Spearman):')
for col, lab in [('tasa_total', 'nivel urgencias 65+'), ('tasa_trauma', 'nivel traumatismos'), ('resp_trauma_pct', 'respuesta de traumatismos al calor'), ('k', 'exposición simulada')]:
    print(f'   {lab:36s} {T[[col, "vuln"]].corr(method="spearman").iloc[0, 1]:+.2f}')
print(f'traumatismos: respuesta media +{100*(np.exp(mu)-1):.1f}% por DE; τ = {np.sqrt(tau2):.4f}; rango tras contraer: {T.resp_trauma_pct.min():+.1f}% a {T.resp_trauma_pct.max():+.1f}%')

com = gpd.read_parquet(ROOT / 'data' / 'raw' / 'Cartografía_censo2024_R13_Comunal.parquet')
if com.geometry.name != 'geometry':
    com = com.rename_geometry('geometry')
com['CUT'] = com.CUT.astype(int)
G = com[com.CUT.isin(COMUNAS)].merge(T, left_on='CUT', right_index=True, how='left').to_crs(32719)
panels = [('tasa_total', 'a) Urgencias 65+ en SAPU/SAR\n(por día, cada 1.000 adultos mayores)', 'Blues'),
          ('resp_trauma_pct', 'b) Respuesta de traumatismos 65+ al calor\n(% por DE del índice; contraído)', 'Reds'),
          ('k', 'c) Exposición simulada relativa\n(días calurosos)', 'Oranges'),
          ('vuln', 'd) % adultos mayores en manzanas\nde vulnerabilidad alta', 'Purples')]
fig, axs = plt.subplots(2, 2, figsize=(12, 12))
for ax, (col, title, cmap) in zip(axs.ravel(), panels):
    G.plot(column=col, cmap=cmap, legend=True, ax=ax, edgecolor='white', linewidth=0.5,
           legend_kwds={'shrink': 0.6}, missing_kwds={'color': 'lightgrey', 'label': 'sin dato'})
    ax.set_title(title, fontsize=11); ax.set_axis_off()
fig.suptitle('Gran Santiago, veranos 2011–2026 (sin 2020–2022)', fontsize=13)
plt.tight_layout()
fig.savefig(V / 'mapa_urgencias_comunas.png', dpi=130)
print('mapa guardado')
