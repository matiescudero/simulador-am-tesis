# -*- coding: utf-8 -*-
"""EXPLORATORY, descriptive (requested 2026-10-21 to *see* the spatial pattern): per municipality (and per SAPU/SAR site),
observed / expected deaths and urgency visits on hot days, for several causes and hot-day definitions, compared with the
simulated relative burden k. Expected = same municipality, same season and month, non-hot days, × city day-of-week factor.
Placebo: the same map built from random sets of non-hot days of equal size; the observed correlation with k is compared
with the placebo distribution (one-sided: a positive association is what the simulator predicts)."""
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
NPLAC = 200
rng = np.random.default_rng(2110)
lines = []
def say(s=''):
    lines.append(s); print(s, flush=True)

# ── exposure: city index (lag 0–2) and k_c on hot days ──
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load', 'T_max']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group', 'geometry'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
vuln_c = manz.assign(v=(manz.vuln_group == 'alta') * manz.n_edad_60_mas).groupby('CUT').v.sum() / am_c
cal = pd.date_range(E.fecha.min(), E.fecha.max())
city = (E.groupby('fecha').heat_load.sum() / am_c.sum()).reindex(cal).rolling(3, min_periods=3).mean()
tmax = E.groupby('fecha').T_max.first().reindex(cal).rolling(3, min_periods=3).mean()
ec = (E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c).reindex(cal).rolling(3, min_periods=3).mean()
seas = np.where(cal.month >= 11, cal.year + 1, cal.year)
days = cal[np.isin(cal.month, [11, 12, 1, 2, 3]) & (seas >= 2011) & ~np.isin(cal.year, [2020, 2021, 2022]) & city.notna().values]
HOT = {'índice simulado, 10% más caluroso': days[city.loc[days] >= city.loc[days].quantile(0.90)],
       'índice simulado, 5% más caluroso': days[city.loc[days] >= city.loc[days].quantile(0.95)],
       'T máx, 10% más caluroso': days[tmax.loc[days] >= tmax.loc[days].quantile(0.90)]}
k_c = ec.loc[HOT['índice simulado, 10% más caluroso']].mean() / city.loc[HOT['índice simulado, 10% más caluroso']].mean()

# ── outcomes: municipality × day ──
X = pd.read_parquet(V / 'muertes_exploratorio.parquet')
X = X[X.c.isin(COMUNAS)]
OUTC = {}
for col, lab in [('total_natural', 'Muertes 60+ naturales'), ('O2_circulatorio', 'Muertes 60+ circulatorias'),
                 ('O3_respiratorio', 'Muertes 60+ respiratorias'), ('O1_otro_lugar', 'Muertes 60+ fuera de casa y hospital')]:
    OUTC[lab] = X.groupby(['fecha', 'c'])[col].sum().unstack()
for e in ('60-74', '75-84', '85+'):      # same age band compared across municipalities (age composition differs by municipality)
    OUTC[f'Muertes {e} naturales'] = X[X.edad == e].groupby(['fecha', 'c']).total_natural.sum().unstack()
U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)
U = U[U.comuna_m.isin(COMUNAS)]
U['c'] = U.comuna_m.astype(int)
# drop establishment-days that look like reporting gaps (as in the earlier urgency analyses)
tot = U[U.idcausa == 1].groupby(['id', 'fecha']).m65.sum()
U['season'] = np.where(U.fecha.dt.month >= 11, U.fecha.dt.year + 1, U.fecha.dt.year)
med = tot.reset_index().assign(season=lambda d: np.where(d.fecha.dt.month >= 11, d.fecha.dt.year + 1, d.fecha.dt.year)) \
         .groupby(['id', 'season']).m65.median()
okd = tot[tot.values >= 0.3 * med.reindex(pd.MultiIndex.from_arrays([tot.index.get_level_values(0),
          np.where(tot.index.get_level_values(1).month >= 11, tot.index.get_level_values(1).year + 1, tot.index.get_level_values(1).year)])).values].index
U = U.set_index(['id', 'fecha']).loc[lambda d: d.index.isin(okd)].reset_index()
for ic, lab in [(1, 'Urgencias 65+ total'), (18, 'Urgencias 65+ traumatismos'), (2, 'Urgencias 65+ respiratorias'), (12, 'Urgencias 65+ circulatorias')]:
    OUTC[lab] = U[U.idcausa == ic].groupby(['fecha', 'c']).m65.sum().unstack()

def obs_exp(Y, hot, base):
    """O and E per unit over `hot` days; E from `base` days of the same season and month × city day-of-week factor."""
    Y = Y.reindex(days)
    present = Y.notna()
    Y = Y.fillna(0)
    key = pd.DataFrame({'s': np.where(days.month >= 11, days.year + 1, days.year), 'm': days.month}, index=days)
    dowf = Y.loc[base].sum(axis=1).groupby(base.dayofweek).mean(); dowf = dowf / dowf.mean()
    adj = Y.div(dowf.reindex(days.dayofweek).values, axis=0)
    rate = adj.loc[base].where(present.loc[base]).groupby([key.loc[base].s, key.loc[base].m]).mean()
    r = rate.reindex(pd.MultiIndex.from_arrays([key.loc[hot].s, key.loc[hot].m])).values * dowf.reindex(hot.dayofweek).values[:, None]
    r = np.where(present.loc[hot].values, r, np.nan)
    ok = ~np.isnan(r)
    O = pd.Series(np.where(ok, Y.loc[hot].values, 0).sum(0), index=Y.columns)
    Ex = pd.Series(np.nansum(r, 0), index=Y.columns)
    return O, Ex

def corr_k(O, Ex, k):
    m = (Ex > 5)
    return stats.spearmanr((O / Ex)[m], k.reindex(O.index)[m]).correlation

(OUT / 'por_comuna.csv').unlink(missing_ok=True)
say('EXPLORATORIO — mapas de exceso en días calurosos vs carga simulada (k). Placebo: días al azar no calurosos.')
say(f'veranos 2011–2026 (sin 2020–2022): {len(days)} días | k_c: Spearman con vulnerabilidad {stats.spearmanr(k_c, vuln_c.reindex(k_c.index)).correlation:+.2f}')
rows, keep = [], {}
for hl, hot in HOT.items():
    nonhot = days.difference(hot)
    for lab, Y in OUTC.items():
        O, Ex = obs_exp(Y, hot, nonhot)
        r_obs = corr_k(O, Ex, k_c)
        r_v = corr_k(O, Ex, vuln_c)
        plac = []
        for _ in range(NPLAC):
            ph = pd.DatetimeIndex(np.sort(rng.choice(nonhot, len(hot), replace=False)))
            Op, Ep = obs_exp(Y, ph, nonhot.difference(ph))
            plac.append(corr_k(Op, Ep, k_c))
        plac = np.array(plac)
        p = (np.sum(plac >= r_obs) + 1) / (NPLAC + 1)
        oe_city = O.sum() / Ex.sum()
        rows.append(dict(dias=hl, desenlace=lab, n_hot=len(hot), O=O.sum(), OE_ciudad=oe_city, rho_k=r_obs, rho_vuln=r_v,
                         placebo_p2_5=np.percentile(plac, 2.5), placebo_p97_5=np.percentile(plac, 97.5), p_placebo=p))
        say(f'[{hl}] {lab}: O/E ciudad {oe_city:.3f} | Spearman(O/E, k) {r_obs:+.2f} (placebo 95%: {np.percentile(plac, 2.5):+.2f} a {np.percentile(plac, 97.5):+.2f}; p={p:.2f}) | Spearman(O/E, vuln) {r_v:+.2f}')
        keep[(hl, lab)] = (O, Ex, plac)
        pd.DataFrame({'O': O, 'E': Ex, 'OE': O / Ex, 'k': k_c.reindex(O.index), 'vuln': vuln_c.reindex(O.index)}) \
            .assign(dias=hl, desenlace=lab).to_csv(OUT / 'por_comuna.csv', mode='a', header=not (OUT / 'por_comuna.csv').exists())
R = pd.DataFrame(rows)
R.to_csv(OUT / 'mapas_exceso_resultados.csv', index=False)
say(f'\nPruebas: {len(R)}. Con p<0,05 esperaríamos ~{0.05 * len(R):.1f} por azar; observadas: {(R.p_placebo < 0.05).sum()}.')

# ── level map (rates on ALL summer days), to show where the strong spatial pattern is ──
Yn = OUTC['Muertes 60+ naturales'].reindex(days).fillna(0)
rate = Yn.sum() / am_c.reindex(Yn.columns) / (len(days) / 151) * 1000      # deaths per 1,000 older adults per summer
say(f'\nNIVEL (todas las muertes de verano por 1.000 AM): rango {rate.min():.1f}–{rate.max():.1f} | Spearman con k {stats.spearmanr(rate, k_c.reindex(rate.index)).correlation:+.2f} | con vulnerabilidad {stats.spearmanr(rate, vuln_c.reindex(rate.index)).correlation:+.2f}')
O, Ex, plac = keep[('índice simulado, 10% más caluroso', 'Muertes 60+ naturales')]
oe = O / Ex
hot = HOT['índice simulado, 10% más caluroso']
exc_1000 = (O - Ex) / am_c.reindex(O.index) * 1000
say(f'EXCESO en días calurosos (O−E) por 1.000 AM en 15 veranos: rango {exc_1000.min():+.2f} a {exc_1000.max():+.2f}; total ciudad {(O - Ex).sum():+.0f} muertes')
nonhot = days.difference(hot)
ph = pd.DatetimeIndex(np.sort(np.random.default_rng(7).choice(nonhot, len(hot), replace=False)))
Op, Ep = obs_exp(OUTC['Muertes 60+ naturales'], ph, nonhot.difference(ph))
oep = Op / Ep
(OUT / 'mapas_exceso_resultados.txt').write_text('\n'.join(lines), encoding='utf-8')

# ── figure ──
com = gpd.GeoDataFrame({'CUT': manz.CUT.values}, geometry=manz.to_crs(32719).geometry.buffer(40).values, crs=32719).dissolve('CUT')
com['geometry'] = com.geometry.buffer(-35)
fig, axs = plt.subplots(2, 3, figsize=(14, 9.5))
def cmap(ax, vals, title, cm, vmin, vmax, lab):
    g = com.join(vals.rename('v'))
    g.plot(column='v', ax=ax, cmap=cm, vmin=vmin, vmax=vmax, edgecolor='#666666', lw=0.3, legend=True,
           legend_kwds={'shrink': 0.6, 'label': lab}, missing_kwds={'color': '#eeeeee'})
    ax.set_axis_off(); ax.set_title(title, fontsize=9.5, loc='left')
cmap(axs[0, 0], k_c, '(a) Simulador: carga relativa k', 'RdYlBu_r', 0.7, 1.3, 'k')
cmap(axs[0, 1], rate, '(b) Mortalidad 60+ en verano (NIVEL, todos los días)', 'Reds', rate.quantile(.02), rate.quantile(.98), 'muertes / 1.000 AM / verano')
cmap(axs[0, 2], oe, f'(c) Días calurosos: observadas / esperadas ({len(hot)} días)', 'RdBu_r', 0.75, 1.25, 'O/E')
cmap(axs[1, 0], oep, f'(d) PLACEBO: {len(hot)} días al azar no calurosos', 'RdBu_r', 0.75, 1.25, 'O/E')
ax = axs[1, 1]
lo = stats.chi2.ppf(0.025, 2 * O) / 2 / Ex; hi = stats.chi2.ppf(0.975, 2 * (O + 1)) / 2 / Ex
kk = k_c.reindex(O.index)
ax.errorbar(kk, oe, yerr=[oe - lo, hi - oe], fmt='o', ms=4, color='#c0392b', ecolor='#e6b0aa', lw=0.8)
ax.axhline(O.sum() / Ex.sum(), color='grey', lw=0.8, ls='--')
ax.set_xlabel('k simulado (comuna)'); ax.set_ylabel('O/E en días calurosos (IC 95%)')
ax.set_title(f'(e) Exceso vs simulador: Spearman {corr_k(O, Ex, k_c):+.2f}', fontsize=9.5, loc='left')
ax = axs[1, 2]
sub = R[R.dias == 'índice simulado, 10% más caluroso'].reset_index(drop=True)
yy = np.arange(len(sub))[::-1]
ax.hlines(yy, sub.placebo_p2_5, sub.placebo_p97_5, color='#bbbbbb', lw=6, label='rango del placebo (95%)')
ax.plot(sub.rho_k, yy, 'o', color='#c0392b', label='días calurosos')
ax.axvline(0, color='k', lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels(sub.desenlace, fontsize=8)
ax.set_xlabel('Spearman (O/E, k) entre comunas'); ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
ax.set_title('(f) Todas las causas: ¿se sale del ruido?', fontsize=9.5, loc='left')
fig.tight_layout()
fig.savefig(OUT / 'mapas_exceso.png', dpi=150, bbox_inches='tight')
print('ok')
