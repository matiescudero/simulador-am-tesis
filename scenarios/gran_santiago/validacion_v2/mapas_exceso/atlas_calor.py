# -*- coding: utf-8 -*-
"""DESCRIPTIVE heat-attributable mortality atlas (22-oct-2026), no simulator. Uses every summer day (Nov–Mar, 1997–2026 without
2020–2022), not only the hottest 10%.
Heat term: h = max(0, T3 − T0), T3 = 3-day mean of the daily maximum temperature (ERA5-Land, central cell; day and two
previous days); T0 chosen once at city level (best quasi-Poisson deviance over 24–30 °C).
Per municipality × age band (60–74, 75–84, 85+): quasi-Poisson GLM of daily natural deaths of residents with summer-year and
month fixed effects, day of week, holidays and β·h → β = log rate ratio per °C above T0.
Empirical Bayes: within each age band, β is shrunk towards the city mean by its precision (DerSimonian–Laird τ²).
Heat-attributable deaths = Σ_days deaths × (1 − exp(−β·h)). Age-adjusted rate = Σ_bands w_band × attributable deaths /
population (Census 2024 microdata) per summer, w = city population shares."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import statsmodels.api as sm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dateutil.easter import easter
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
OUT = V / 'mapas_exceso'
src = (OUT / 'atlas_deis.py').read_text(encoding='utf-8').split("rows, ficha = [], []")[0]
ns = {'__file__': str(OUT / 'atlas_deis.py')}; exec(compile(src, 'atlas_deis_head', 'exec'), ns)
NAMES, N, t3, tmax, summer, com = ns['NAMES'], ns['N'], ns['t3'], ns['tmax'], ns['summer'], ns['com']
COMUNAS = list(NAMES); AGES = ['60-74', '75-84', '85+']
SECT = {'Oriente': [13132, 13114, 13115, 13123, 13113, 13120], 'Centro': [13101, 13106, 13108, 13127, 13126],
        'Norte': [13104, 13107, 13125, 13128], 'Poniente': [13124, 13103, 13117, 13119, 13102],
        'Sur': [13121, 13130, 13129, 13109, 13105, 13116, 13111, 13131, 13112, 13401], 'Suroriente': [13118, 13122, 13110, 13201]}
SEC_OF = {c: k for k, cs in SECT.items() for c in cs}
pop = pd.read_csv(OUT / 'poblacion_60mas_edad_comuna_censo2024.csv', index_col='c')[AGES]
w_pop = pop.sum() / pop.sum().sum()
N = N.assign(g=pd.cut(N.edad, [60, 75, 85, 200], right=False, labels=AGES).astype(str))

days = summer(pd.date_range('1996-11-01', N.fecha.max()))
hol = set()
for yy in range(1996, 2027):
    hol |= {pd.Timestamp(yy, 12, 24), pd.Timestamp(yy, 12, 25), pd.Timestamp(yy, 12, 31), pd.Timestamp(yy, 1, 1)}
    e = pd.Timestamp(easter(yy)); hol |= {e - pd.Timedelta(days=2), e - pd.Timedelta(days=1)}
base = pd.DataFrame({'season': np.where(days.month >= 11, days.year + 1, days.year), 'month': days.month, 'dow': days.dayofweek,
                     'hol': days.isin(hol).astype(int), 'T3': t3.reindex(days).values}, index=days)
Z = pd.get_dummies(base[['season', 'month', 'dow']].astype(str), drop_first=True).astype(float)
Z.insert(0, 'const', 1.0); Z['hol'] = base.hol.values
n_summers = base.season.nunique()

# ── threshold at city level ──
city = N.groupby('fecha').size().reindex(days).fillna(0)
dev = {}
for T0 in np.arange(24, 30.5, 0.5):
    X = Z.assign(h=np.maximum(0, base.T3 - T0))
    dev[T0] = sm.GLM(city.values, X.values, family=sm.families.Poisson()).fit().deviance
T0 = min(dev, key=dev.get)
h = np.maximum(0, base.T3 - T0).values
X = Z.assign(h=h).values
fc = sm.GLM(city.values, X, family=sm.families.Poisson()).fit(scale='X2')
lines = [f'Umbral elegido a nivel ciudad: T0 = {T0:.1f} °C (T máx, promedio de 3 días); días sobre el umbral: {(h > 0).sum()} de {len(h)}',
         f'Ciudad: +{100 * (np.exp(fc.params[-1]) - 1):.1f}% de muertes 60+ por cada °C sobre {T0:.1f} °C (IC95 '
         f'{100 * (np.exp(fc.params[-1] - 1.96 * fc.bse[-1]) - 1):+.1f} a {100 * (np.exp(fc.params[-1] + 1.96 * fc.bse[-1]) - 1):+.1f}%); '
         f'muertes atribuibles en {n_summers} veranos: {(city.values * (1 - np.exp(-fc.params[-1] * h))).sum():.0f}']

# ── municipality × age band ──
rows = []
for g in AGES:
    Y = N[N.g == g].groupby(['fecha', 'c']).size().unstack().reindex(index=days, columns=COMUNAS).fillna(0)
    for c in COMUNAS:
        f = sm.GLM(Y[c].values, X, family=sm.families.Poisson()).fit(scale='X2')
        rows.append(dict(c=c, g=g, b=f.params[-1], se=f.bse[-1], deaths=Y[c].sum(), y=Y[c].values))
R = pd.DataFrame(rows)
for g, s in R.groupby('g'):
    w = 1 / s.se ** 2; mu = np.sum(w * s.b) / w.sum(); Q = np.sum(w * (s.b - mu) ** 2)
    tau2 = max(0.0, (Q - (len(s) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    shrink = tau2 / (tau2 + s.se ** 2)
    R.loc[s.index, 'b_eb'] = mu + shrink * (s.b - mu)
    R.loc[s.index, 'se_eb'] = np.sqrt(shrink * s.se ** 2) if tau2 > 0 else 0.0
    I2 = max(0.0, (Q - (len(s) - 1)) / Q) if Q > 0 else 0.0
    lines.append(f'{g}: media {100 * (np.exp(mu) - 1):+.1f}%/°C | heterogeneidad entre comunas I² = {100 * I2:.0f}% '
                 f'(Q = {Q:.0f}, gl {len(s) - 1}) | τ = {np.sqrt(tau2):.4f}')
R['AD'] = [np.sum(r.y * (1 - np.exp(-r.b * h))) for r in R.itertuples()]
R['AD_eb'] = [np.sum(r.y * (1 - np.exp(-r.b_eb * h))) for r in R.itertuples()]
R['pop'] = [pop.loc[r.c, r.g] for r in R.itertuples()]
ws = R.g.map(w_pop)
def per_c(col):
    return (R.assign(v=ws * R[col] / R['pop'] / n_summers * 1000).groupby('c').v.sum())
rate_raw, rate_eb = per_c('AD'), per_c('AD_eb')
ad_tot = R.groupby('c').AD_eb.sum() / n_summers
rr_raw = R.assign(v=ws * R.b).groupby('c').v.sum(); rr_eb = R.assign(v=ws * R.b_eb).groupby('c').v.sum()
se_raw = np.sqrt(R.assign(v=(ws * R.se) ** 2).groupby('c').v.sum())
af = R.groupby('c').AD_eb.sum() / R.groupby('c').deaths.sum() * 100
T = pd.DataFrame({'comuna': pd.Series(NAMES), 'muertes_calor_por_verano': ad_tot, 'tasa_aj_1000_bruta': rate_raw, 'tasa_aj_1000_suav': rate_eb,
                  'pct_por_C_bruto': 100 * (np.exp(rr_raw) - 1), 'pct_por_C_lo': 100 * (np.exp(rr_raw - 1.96 * se_raw) - 1),
                  'pct_por_C_hi': 100 * (np.exp(rr_raw + 1.96 * se_raw) - 1), 'pct_por_C_suav': 100 * (np.exp(rr_eb) - 1),
                  'fraccion_atribuible_pct': af})
T.to_csv(OUT / 'atlas_calor_por_comuna.csv')
S = R.assign(sec=R.c.map(SEC_OF))
sec_ad = S.groupby('sec').AD.sum() / n_summers
sec_rate = S.groupby(['sec', 'g']).AD.sum() / S.groupby(['sec', 'g'])['pop'].sum()
sec_rate = (sec_rate.unstack()[AGES] * w_pop).sum(1) / n_summers * 1000
lines.append('\nPor sector (estimación sin suavizar): ' + ' | '.join(f'{k}: {sec_ad[k]:.0f} muertes por calor/verano, tasa aj. {sec_rate[k]:.2f} por 1.000 AM'
                                                                   for k in sec_ad.sort_values().index))
lines.append('\nComunas (tasa ajustada suavizada, por 1.000 AM 60+ por verano), de mayor a menor:\n' +
             T.sort_values('tasa_aj_1000_suav', ascending=False)[['comuna', 'muertes_calor_por_verano', 'tasa_aj_1000_suav', 'pct_por_C_bruto',
                                                                    'pct_por_C_lo', 'pct_por_C_hi']].round(2).to_string(index=False))

# ── figure ──
fig, axs = plt.subplots(2, 3, figsize=(17, 11.5), gridspec_kw={'wspace': 0.12, 'hspace': 0.18})
vmax = max(rate_raw.quantile(.97), rate_eb.max()); vmin = 0
from matplotlib.colors import TwoSlopeNorm
def m(ax, v, t, cm, a, b, lab):
    kw = dict(norm=TwoSlopeNorm(0, a, b)) if a < 0 else dict(vmin=a, vmax=b)
    com.join(v.rename('v')).plot(column='v', ax=ax, cmap=cm, edgecolor='#666666', lw=0.3, legend=True,
                                 legend_kwds={'shrink': 0.6, 'label': lab, 'location': 'left' if ax is axs[1, 1] else 'right'}, **kw)
    ax.set_axis_off(); ax.set_title(t, fontsize=10.5, loc='left')
m(axs[0, 0], ad_tot, '(a) Muertes atribuibles al calor\npor verano (número, suavizado)', 'Reds', 0, ad_tot.quantile(.97), 'muertes por verano')
m(axs[0, 1], rate_raw, '(b) Tasa de muertes por calor, ajustada por edad\nSIN suavizar', 'Reds', vmin, vmax, 'por 1.000 AM 60+ por verano')
m(axs[0, 2], rate_eb, '(c) Tasa de muertes por calor, ajustada por edad\nSUAVIZADA (comunas inciertas → promedio)', 'Reds', vmin, vmax, 'por 1.000 AM 60+ por verano')
p_raw, p_eb = 100 * (np.exp(rr_raw) - 1), 100 * (np.exp(rr_eb) - 1)
m(axs[1, 0], p_raw, f'(d) % más muertes por cada °C sobre {T0:.1f} °C\nSIN suavizar (ajustado por edad)', 'RdBu_r', -4, 10, '% por °C')
m(axs[1, 1], p_eb, f'(e) % más muertes por cada °C sobre {T0:.1f} °C\nSUAVIZADO', 'RdBu_r', -4, 10, '% por °C')
ax = axs[1, 2]
s = p_raw.sort_values(); y = np.arange(len(s))
lo, hi = T.pct_por_C_lo.reindex(s.index), T.pct_por_C_hi.reindex(s.index)
ax.errorbar(s.values, y, xerr=[s - lo, hi - s], fmt='o', ms=4, color='#c0392b', ecolor='#dddddd')
ax.scatter(p_eb.reindex(s.index), y, marker='|', s=80, color='k', zorder=4, label='suavizado')
city_std = 100 * (np.exp(sum(w_pop[g] * R[R.g == g].b_eb.mean() for g in AGES)) - 1)
ax.axvline(0, color='k', lw=0.6); ax.axvline(city_std, color='#c0392b', ls='--', lw=0.8, label='ciudad (ajustada por edad)')
ax.set_yticks(y); ax.set_yticklabels([NAMES[c] for c in s.index], fontsize=8.5)
ax.set_xlabel(f'% más muertes por °C sobre {T0:.1f} °C (IC 95%)'); ax.legend(fontsize=8.5, loc='lower right', frameon=False)
ax.spines[['top', 'right']].set_visible(False); ax.set_title('(f) Comunas ordenadas', fontsize=10.5, loc='left')
fig.suptitle(f'Muertes de 60+ atribuibles al calor por comuna de residencia, DEIS, {n_summers} veranos (1997–2026 sin 2020–22), '
             f'todos los días de verano — sin simulador', fontsize=12, x=0.01, ha='left')
fig.savefig(OUT / 'atlas_calor.png', dpi=95, bbox_inches='tight'); plt.close(fig)
(OUT / 'atlas_calor_resultados.txt').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines[:12]))
