# -*- coding: utf-8 -*-
"""DESCRIPTIVE, age-adjusted version of atlas_deis.py (22-oct-2026), no simulator.
Level: directly age-standardised summer death rate (60–74 / 75–84 / 85+, weights = city population 60+ by age, Census 2024
microdata), using the summers 2015–2026 without 2020–2022 so that the denominators (2024) are close in time.
Heat excess: observed / expected on hot days computed within each age band (each municipality × band against its own
non-hot days), then combined with fixed weights = city-wide share of expected hot-day deaths by band, so every municipality
is shown as if it had the city's age mix. 95% intervals by the delta method (Poisson). Hot days and deaths as in atlas_deis.py.
Urgency visits come only as one 65+ group and cannot be age-adjusted."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
OUT = V / 'mapas_exceso'
import importlib.util
spec = importlib.util.spec_from_file_location('ad', OUT / 'atlas_deis.py')   # reuse NAMES, hot days and deaths without re-plotting
src = (OUT / 'atlas_deis.py').read_text(encoding='utf-8').split("rows, ficha = [], []")[0]
ns = {'__file__': str(OUT / 'atlas_deis.py')}; exec(compile(src, 'atlas_deis_head', 'exec'), ns)
NAMES, N, t3, summer, com, analyse = ns['NAMES'], ns['N'], ns['t3'], ns['summer'], ns['com'], ns['analyse']
COMUNAS = list(NAMES)
AGES = ['60-74', '75-84', '85+']
SECT = {'Oriente': [13132, 13114, 13115, 13123, 13113, 13120], 'Centro': [13101, 13106, 13108, 13127, 13126],
        'Norte': [13104, 13107, 13125, 13128], 'Poniente': [13124, 13103, 13117, 13119, 13102],
        'Sur': [13121, 13130, 13129, 13109, 13105, 13116, 13111, 13131, 13112, 13401], 'Suroriente': [13118, 13122, 13110, 13201]}
SEC_OF = {c: k for k, cs in SECT.items() for c in cs}
pop = pd.read_csv(OUT / 'poblacion_60mas_edad_comuna_censo2024.csv', index_col='c')[AGES]
w_pop = pop.sum() / pop.sum().sum()
N = N.assign(g=pd.cut(N.edad, [60, 75, 85, 200], right=False, labels=AGES).astype(str))
daily = lambda df: df.groupby(['fecha', 'c']).size().unstack().reindex(columns=COMUNAS).fillna(0)
OUTC = {'Muertes 60+ (todas las naturales)': N, 'Muertes 60+ en la casa': N[N.lugar == 'casa'],
        'Muertes 60+ fuera de casa y hospital': N[N.lugar == 'otro']}


def level_std(df):
    d = df[(df.fecha >= '2014-11-01')]
    days = summer(pd.date_range('2014-11-01', d.fecha.max()))
    d = d[d.fecha.isin(days)]
    n_s = len(set(np.where(days.month >= 11, days.year + 1, days.year)))
    cnt = d.groupby(['c', 'g']).size().unstack().reindex(index=COMUNAS, columns=AGES).fillna(0)
    rate = cnt / pop.reindex(COMUNAS) / n_s * 1000
    crude = cnt.sum(1) / pop.reindex(COMUNAS).sum(1) / n_s * 1000
    return crude, (rate * w_pop).sum(1)


def excess_std(df):
    res = {a: analyse(daily(df[df.g == a])) for a in AGES}
    O = pd.DataFrame({a: res[a]['O'] for a in AGES}); E = pd.DataFrame({a: res[a]['E'] for a in AGES})
    w = E.sum() / E.sum().sum()                                   # city share of expected hot-day deaths by band
    r = (O / E).where(E > 0)
    adj = (r * w).sum(1)
    se = np.sqrt(((w ** 2) * O / E ** 2).sum(1))
    crude = O.sum(1) / E.sum(1)
    return crude, adj, adj - 1.96 * se, adj + 1.96 * se, O, E, w


lines, rows = ['Ajuste por edad (Censo 2024: 60–74 / 75–84 / 85+)', f'pesos de población de la ciudad: {w_pop.round(3).to_dict()}'], []
fig, axs = plt.subplots(len(OUTC), 4, figsize=(19, 5.3 * len(OUTC)), gridspec_kw={'wspace': 0.15, 'hspace': 0.3})
for i, (lab, df) in enumerate(OUTC.items()):
    lc, ls_ = level_std(df)
    xc, xa, lo, hi, O, E, w = excess_std(df)
    for c in COMUNAS:
        rows.append(dict(desenlace=lab, comuna=NAMES[c], tasa_cruda=lc[c], tasa_ajustada=ls_[c], OE_crudo=xc[c], OE_ajustado=xa[c],
                         OE_aj_lo=lo[c], OE_aj_hi=hi[c], casos_calor=int(O.loc[c].sum())))
    vmax = max(lc.quantile(.98), ls_.quantile(.98)); vmin = min(lc.quantile(.02), ls_.quantile(.02))
    for j, (vals, t, cm, a, b) in enumerate([(lc, '(1) NIVEL crudo', 'Reds', vmin, vmax), (ls_, '(2) NIVEL ajustado por edad', 'Reds', vmin, vmax),
                                             (xc, '(3) EXCESO en calor, crudo', 'RdBu_r', 0.7, 1.3), (xa, '(4) EXCESO en calor, ajustado por edad', 'RdBu_r', 0.7, 1.3)]):
        ax = axs[i, j]
        com.join(vals.rename('v')).plot(column='v', ax=ax, cmap=cm, vmin=a, vmax=b, edgecolor='#666666', lw=0.3, legend=True,
                                         legend_kwds={'shrink': 0.55, 'label': 'muertes / 1.000 AM / verano' if j < 2 else 'O/E (1 = normal)'})
        ax.set_axis_off(); ax.set_title((lab + '\n' if j == 0 else '\n') + t, fontsize=10, loc='left')
    axs[i, 0].text(0, -0.03, 'veranos 2015–2026 (sin 2020–22)', transform=axs[i, 0].transAxes, fontsize=8.5, va='top')
    axs[i, 2].text(0, -0.03, 'veranos 1997–2026 (sin 2020–22)', transform=axs[i, 2].transAxes, fontsize=8.5, va='top')
    s_c = (lc.rank() - ls_.rank()).abs()
    lines.append(f'\n{lab}\n  nivel: rango crudo {lc.min():.1f}–{lc.max():.1f}, ajustado {ls_.min():.1f}–{ls_.max():.1f}; '
                 f'Spearman crudo vs ajustado {lc.rank().corr(ls_.rank()):.2f}; mayor cambio de puesto: '
                 + ', '.join(f'{NAMES[c]} ({int(lc.rank()[c])}→{int(ls_.rank()[c])})' for c in s_c.sort_values().index[-4:]))
    lines.append(f'  exceso: ciudad crudo {100 * (O.values.sum() / E.values.sum() - 1):+.1f}%; pesos por edad {w.round(2).to_dict()}; '
                 f'Spearman crudo vs ajustado {xc.rank().corr(xa.rank()):.2f}')
    sec = []
    for k, cs in SECT.items():
        Os, Es = O.loc[cs].sum(), E.loc[cs].sum()
        r_ = (Os / Es * w).sum(); se_ = np.sqrt((w ** 2 * Os / Es ** 2).sum())
        sec.append(f'{k} {100 * (r_ - 1):+.1f}% [{100 * (r_ - 1.96 * se_ - 1):+.0f}, {100 * (r_ + 1.96 * se_ - 1):+.0f}]')
    lines.append('  exceso ajustado por sector: ' + ' | '.join(sec))
fig.suptitle('Defunciones DEIS, 60+, Gran Santiago: crudo vs ajustado por edad (sin simulador)', fontsize=12, x=0.01, ha='left')
fig.savefig(OUT / 'atlas_edad.png', dpi=95, bbox_inches='tight'); plt.close(fig)
pd.DataFrame(rows).to_csv(OUT / 'atlas_edad_por_comuna.csv', index=False)
(OUT / 'atlas_edad_resultados.txt').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
