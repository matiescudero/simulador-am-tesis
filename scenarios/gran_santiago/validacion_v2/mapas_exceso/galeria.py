# -*- coding: utf-8 -*-
"""EXPLORATORY, visual (22-oct-2026): heat-isolated maps. For each outcome, observed/expected on the 10% hottest days of the
city index (each municipality against its own non-hot days of the same season and month), next to the same map built from
two random sets of non-hot days (placebo). Second figure: the same aggregated to 6 sectors, with 95% intervals.
Hospital discharges are not shown: the public file only has the year."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
OUT = V / 'mapas_exceso'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
SECT = {'Oriente': [13132, 13114, 13115, 13123, 13113, 13120], 'Centro': [13101, 13106, 13108, 13127, 13126],
        'Norte': [13104, 13107, 13125, 13128], 'Poniente': [13124, 13103, 13117, 13119, 13102],
        'Sur': [13121, 13130, 13129, 13109, 13105, 13116, 13111, 13131, 13112, 13401], 'Suroriente': [13118, 13122, 13110, 13201]}
SEC_OF = {c: s for s, cs in SECT.items() for c in cs}

# ── exposure and days (as in mapas_exceso.py) ──
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'geometry'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
cal = pd.date_range(E.fecha.min(), E.fecha.max())
city = (E.groupby('fecha').heat_load.sum() / am_c.sum()).reindex(cal).rolling(3, min_periods=3).mean()
ec = (E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c).reindex(cal).rolling(3, min_periods=3).mean()
seas = np.where(cal.month >= 11, cal.year + 1, cal.year)
days = cal[np.isin(cal.month, [11, 12, 1, 2, 3]) & (seas >= 2011) & ~np.isin(cal.year, [2020, 2021, 2022]) & city.notna().values]
hot = days[city.loc[days] >= city.loc[days].quantile(0.90)]
nonhot = days.difference(hot)
k_c = ec.loc[hot].mean() / city.loc[hot].mean()

# ── outcomes ──
X = pd.read_parquet(V / 'muertes_exploratorio.parquet'); X = X[X.c.isin(COMUNAS)]
OUTC = {'Muertes 60+ (naturales)': X.groupby(['fecha', 'c']).total_natural.sum().unstack(),
        'Muertes 85+ (naturales)': X[X.edad == '85+'].groupby(['fecha', 'c']).total_natural.sum().unstack(),
        'Muertes 60+ circulatorias': X.groupby(['fecha', 'c']).O2_circulatorio.sum().unstack(),
        'Muertes 60+ fuera de casa y hospital': X.groupby(['fecha', 'c']).O1_otro_lugar.sum().unstack()}
U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)
U = U[U.comuna_m.isin(COMUNAS)]; U['c'] = U.comuna_m.astype(int)
tot = U[U.idcausa == 1].groupby(['id', 'fecha']).m65.sum().rename('t').reset_index()
tot['season'] = np.where(tot.fecha.dt.month >= 11, tot.fecha.dt.year + 1, tot.fecha.dt.year)
tot = tot[tot.t >= 0.3 * tot.groupby(['id', 'season']).t.transform('median')]          # drop reporting gaps
U = U.merge(tot[['id', 'fecha']], on=['id', 'fecha'])
OUTC['Urgencias 65+ total (SAPU/SAR)'] = U[U.idcausa == 1].groupby(['fecha', 'c']).m65.sum().unstack()
OUTC['Urgencias 65+ traumatismos'] = U[U.idcausa == 18].groupby(['fecha', 'c']).m65.sum().unstack()


def obs_exp(Y, hd, base):
    """O and E per municipality over `hd`; E from `base` days of the same season and month × city day-of-week factor."""
    Y = Y.reindex(days); present = Y.notna(); Y = Y.fillna(0)
    key = pd.DataFrame({'s': np.where(days.month >= 11, days.year + 1, days.year), 'm': days.month}, index=days)
    dowf = Y.loc[base].sum(axis=1).groupby(base.dayofweek).mean(); dowf = dowf / dowf.mean()
    adj = Y.div(dowf.reindex(days.dayofweek).values, axis=0)
    rate = adj.loc[base].where(present.loc[base]).groupby([key.loc[base].s, key.loc[base].m]).mean()
    r = rate.reindex(pd.MultiIndex.from_arrays([key.loc[hd].s, key.loc[hd].m])).values * dowf.reindex(hd.dayofweek).values[:, None]
    r = np.where(present.loc[hd].values, r, np.nan)
    O = pd.Series(np.where(~np.isnan(r), Y.loc[hd].values, 0).sum(0), index=Y.columns)
    return O, pd.Series(np.nansum(r, 0), index=Y.columns)


rng = np.random.default_rng(22)
plac = [pd.DatetimeIndex(np.sort(rng.choice(nonhot, len(hot), replace=False))) for _ in range(2)]
RES = {}
for lab, Y in OUTC.items():
    RES[lab] = [obs_exp(Y, hot, nonhot)] + [obs_exp(Y, p, nonhot.difference(p)) for p in plac]

# ── municipality polygons ──
com = gpd.GeoDataFrame({'CUT': manz.CUT.values}, geometry=manz.to_crs(32719).geometry.buffer(40).values, crs=32719).dissolve('CUT')
com['geometry'] = com.geometry.buffer(-35)
sec = com.assign(sector=com.index.map(SEC_OF)).dissolve('sector')
Yn = OUTC['Muertes 60+ (naturales)'].reindex(days).fillna(0)
level = Yn.sum() / am_c.reindex(Yn.columns) / (len(days) / 151) * 1000


def draw(ax, vals, title, cmap='RdBu_r', vmin=0.75, vmax=1.25, note=None, geo=com):
    geo.join(vals.rename('v')).plot(column='v', ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor='#555555', lw=0.3,
                                    missing_kwds={'color': '#eeeeee'})
    ax.set_axis_off(); ax.set_title(title, fontsize=9, loc='left')
    if note:
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=8, color='#333333')


def rho(O, Ex):
    m = Ex > 5
    return stats.spearmanr((O / Ex)[m], k_c.reindex(O.index)[m]).correlation


# ── Figure A: gallery ──
n = len(OUTC)
fig, axs = plt.subplots(n + 1, 3, figsize=(10, 3.6 * (n + 1)), gridspec_kw={'hspace': 0.45, 'wspace': 0.05})
draw(axs[0, 0], k_c, 'MODELO: carga de calor al caminar (k)', 'RdYlBu_r', 0.7, 1.3, 'azul = menos calor')
draw(axs[0, 1], level, 'NIVEL: muertes 60+ por 1.000 AM\npor verano (todos los días)', 'Reds', level.quantile(.02), level.quantile(.98),
     f'{level.min():.0f}–{level.max():.0f}; refleja edad, pobreza, salud')
axs[0, 2].axis('off')
axs[0, 2].text(0, 0.95, 'Cómo leer las filas de abajo\n\n'
               'Rojo = más casos de lo normal para\nesa comuna; azul = menos.\n\n'
               'Columna 1: días calurosos (10%).\nColumnas 2 y 3: el mismo cálculo con\n'
               'días al azar NO calurosos.\n\n'
               'Si el calor dibujara un patrón, la\ncolumna 1 se vería distinta de las\notras dos y parecida al MODELO.\n\n'
               'ρ = correlación con el modelo\n(+1 igual, 0 nada, −1 al revés).', va='top', fontsize=9)
for i, (lab, res) in enumerate(RES.items(), start=1):
    for j, (O, Ex) in enumerate(res):
        t = (f'{lab}\nDÍAS CALUROSOS' if j == 0 else f'Azar {j} (días no calurosos)')
        draw(axs[i, j], O / Ex, t, note=f'ρ con el modelo = {rho(O, Ex):+.2f}')
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(0.75, 1.25))
fig.colorbar(sm, ax=axs[1:, :], shrink=0.25, label='observado / esperado (1 = normal)', location='bottom', pad=0.01)
fig.savefig(OUT / 'galeria_comunas.png', dpi=110, bbox_inches='tight'); plt.close(fig)

# ── Figure B: six sectors ──
k_s = pd.Series({s: np.average(k_c.reindex(cs), weights=am_c.reindex(cs)) for s, cs in SECT.items()})
fig = plt.figure(figsize=(11, 7.6))
axm = [fig.add_axes([0.0, 0.52, 0.32, 0.44]), fig.add_axes([0.33, 0.52, 0.32, 0.44]), fig.add_axes([0.66, 0.52, 0.32, 0.44])]
draw(axm[0], k_s, 'MODELO por sector (k)', 'RdYlBu_r', 0.7, 1.3, geo=sec)
for s, g in sec.iterrows():
    p = g.geometry.representative_point(); axm[0].text(p.x, p.y, s, fontsize=7.5, ha='center')
O, Ex = RES['Muertes 60+ (naturales)'][0]
Os, Es = O.groupby(O.index.map(SEC_OF)).sum(), Ex.groupby(Ex.index.map(SEC_OF)).sum()
draw(axm[1], Os / Es, 'Muertes 60+, días calurosos (O/E)', geo=sec, vmin=0.9, vmax=1.15)
O2, E2 = RES['Muertes 60+ (naturales)'][1]
draw(axm[2], O2.groupby(O2.index.map(SEC_OF)).sum() / E2.groupby(E2.index.map(SEC_OF)).sum(), 'Muertes 60+, azar 1 (O/E)', geo=sec, vmin=0.9, vmax=1.15)
ax = fig.add_axes([0.07, 0.06, 0.88, 0.38])
order = k_s.sort_values().index
cols = {'Muertes 60+ (naturales)': '#c0392b', 'Muertes 85+ (naturales)': '#7d3c98', 'Urgencias 65+ total (SAPU/SAR)': '#2a78d6',
        'Urgencias 65+ traumatismos': '#1baf7a'}
for i, (lab, col) in enumerate(cols.items()):
    O, Ex = RES[lab][0]
    Os, Es = O.groupby(O.index.map(SEC_OF)).sum().reindex(order), Ex.groupby(Ex.index.map(SEC_OF)).sum().reindex(order)
    lo = stats.chi2.ppf(0.025, 2 * Os) / 2 / Es; hi = stats.chi2.ppf(0.975, 2 * (Os + 1)) / 2 / Es
    x = np.arange(len(order)) + (i - 1.5) * 0.17
    ax.errorbar(x, Os / Es, yerr=[Os / Es - lo, hi - Os / Es], fmt='o', color=col, ms=5, capsize=2, label=lab)
ax.axhline(1, color='k', lw=0.6)
ax.set_xticks(range(len(order))); ax.set_xticklabels([f'{s}\nk = {k_s[s]:.2f}' for s in order])
ax.set_ylabel('Observado / esperado\nen días calurosos (IC 95%)')
ax.set_title('Sectores ordenados de MENOS a MÁS carga según el modelo → si el modelo se viera en la salud, los puntos subirían hacia la derecha',
             fontsize=9.5, loc='left')
ax.legend(fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig(OUT / 'sectores.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('ok')
