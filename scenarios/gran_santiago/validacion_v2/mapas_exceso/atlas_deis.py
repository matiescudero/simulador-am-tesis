# -*- coding: utf-8 -*-
"""DESCRIPTIVE atlas of DEIS data (22-oct-2026), no simulator involved. Per municipality of residence (deaths) or of the
facility (urgency visits): (1) level = cases per 1,000 residents aged 60+ per summer; (2) heat excess = observed / expected
on hot days, each municipality against its own non-hot days of the same summer and month (× city day-of-week factor).
Hot day: 3-day mean of the daily maximum temperature (ERA5-Land, central Santiago cell; day and two previous days) in the
top 10% of summer days. Summer = November–March. Deaths: ICD-10 natural causes (no S–Y, no COVID U07/U09/U10), residents
of the 34 municipalities, 1997–2026 without 2020–2022. Urgency visits: SAPU/SAR/SUR, 65+, 2010–2026 without 2020–2022."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
OUT = V / 'mapas_exceso'
NAMES = {13101: 'Santiago', 13102: 'Cerrillos', 13103: 'Cerro Navia', 13104: 'Conchalí', 13105: 'El Bosque', 13106: 'Estación Central',
         13107: 'Huechuraba', 13108: 'Independencia', 13109: 'La Cisterna', 13110: 'La Florida', 13111: 'La Granja', 13112: 'La Pintana',
         13113: 'La Reina', 13114: 'Las Condes', 13115: 'Lo Barnechea', 13116: 'Lo Espejo', 13117: 'Lo Prado', 13118: 'Macul',
         13119: 'Maipú', 13120: 'Ñuñoa', 13121: 'P. Aguirre Cerda', 13122: 'Peñalolén', 13123: 'Providencia', 13124: 'Pudahuel',
         13125: 'Quilicura', 13126: 'Quinta Normal', 13127: 'Recoleta', 13128: 'Renca', 13129: 'San Joaquín', 13130: 'San Miguel',
         13131: 'San Ramón', 13132: 'Vitacura', 13201: 'Puente Alto', 13401: 'San Bernardo'}
COMUNAS = list(NAMES)
MIN_O = 20                       # municipalities with fewer hot-day cases are hatched (too few to read)

# ── hot days from observed temperature only ──
era = pd.read_parquet(ROOT / 'data' / 'raw' / 'era5' / 'era5s_hourly_utc_1996_2026.parquet', columns=['time_utc', 'temperature_2m'])
t = pd.to_datetime(era.time_utc)
t = (t.dt.tz_localize('UTC') if t.dt.tz is None else t).dt.tz_convert('America/Santiago')
tmax = era.temperature_2m.groupby(t.dt.date.values).max(); tmax.index = pd.to_datetime(tmax.index)
cal = pd.date_range('1996-11-01', tmax.index.max())
t3 = tmax.reindex(cal).rolling(3, min_periods=3).mean()
summer = lambda d: d[np.isin(d.month, [11, 12, 1, 2, 3]) & ~np.isin(d.year, [2020, 2021, 2022]) & t3.reindex(d).notna().values]

# ── outcomes ──
D = pd.read_parquet(V / 'defunciones_60mas_gs_1990_2026.parquet')
D = D[D.fecha >= '1996-11-01']
dg = D.DIAG1.fillna('').str.upper()
D['nat'] = ~dg.str[0].isin(list('STVWXY')) & ~dg.str[:3].isin(['U07', 'U09', 'U10'])
D['c'] = pd.to_numeric(D.COD_COMUNA).astype(int); D['edad'] = pd.to_numeric(D.EDAD_CANT)
D['lugar'] = D.LUGAR_DEFUNCION.str[:4].map({'Casa': 'casa', 'Hosp': 'hospital', 'Otro': 'otro'})
N = D[D.nat]
daily = lambda df: df.groupby(['fecha', 'c']).size().unstack().reindex(columns=COMUNAS).fillna(0)
OUT_D = {'Muertes 60+ (todas las naturales)': (daily(N), 'Causas naturales CIE-10; cualquier lugar'),
         'Muertes 60+ en la casa': (daily(N[N.lugar == 'casa']), 'Causas naturales; lugar = casa habitación'),
         'Muertes 60+ fuera de casa y hospital': (daily(N[N.lugar == 'otro']), 'Causas naturales; lugar = "Otro" (ni casa ni hospital)'),
         'Muertes 85+ (naturales)': (daily(N[N.edad >= 85]), 'Causas naturales; 85 años o más')}
U = pd.read_parquet(V / 'urgencias_rm_sapu_2010_2026.parquet')
nm = pd.read_csv(V / 'urg_mapeo_por_nombre.csv').dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int)
U.loc[U.comuna_m.isna(), 'comuna_m'] = U.loc[U.comuna_m.isna(), 'id'].map(nm)
U = U[U.comuna_m.isin(COMUNAS)]; U['c'] = U.comuna_m.astype(int)
tot = U[U.idcausa == 1].groupby(['id', 'fecha']).m65.sum().rename('t').reset_index()
tot['season'] = np.where(tot.fecha.dt.month >= 11, tot.fecha.dt.year + 1, tot.fecha.dt.year)
tot = tot[tot.t >= 0.3 * tot.groupby(['id', 'season']).t.transform('median')]                 # drop reporting gaps
U = U.merge(tot[['id', 'fecha']], on=['id', 'fecha'])
du = lambda ic: U[U.idcausa == ic].groupby(['fecha', 'c']).m65.sum().unstack().reindex(columns=COMUNAS)
OUT_U = {'Urgencias 65+ total (SAPU/SAR/SUR)': (du(1), 'Atenciones de urgencia 65+, comuna del establecimiento'),
         'Urgencias 65+ por traumatismos': (du(18), 'Traumatismos y envenenamientos (S00–T98), 65+')}


def analyse(Y):
    days = summer(Y.index[(Y.index >= '1996-11-01')])
    days = summer(pd.date_range(days.min(), days.max()))
    hot = days[t3.loc[days] >= t3.loc[days].quantile(0.90)]; base = days.difference(hot)
    Y = Y.reindex(days); present = Y.notna(); Y = Y.fillna(0)
    key = pd.DataFrame({'s': np.where(days.month >= 11, days.year + 1, days.year), 'm': days.month}, index=days)
    dowf = Y.loc[base].sum(axis=1).groupby(base.dayofweek).mean(); dowf = dowf / dowf.mean()
    adj = Y.div(dowf.reindex(days.dayofweek).values, axis=0)
    rate = adj.loc[base].where(present.loc[base]).groupby([key.loc[base].s, key.loc[base].m]).mean()
    r = rate.reindex(pd.MultiIndex.from_arrays([key.loc[hot].s, key.loc[hot].m])).values * dowf.reindex(hot.dayofweek).values[:, None]
    r = np.where(present.loc[hot].values, r, np.nan)
    O = pd.Series(np.where(~np.isnan(r), Y.loc[hot].values, 0).sum(0), index=Y.columns)
    E = pd.Series(np.nansum(r, 0), index=Y.columns)
    n_summers = len(set(key.s))
    return dict(O=O, E=E, total=Y.sum(), days=days, hot=hot, n_summers=n_summers,
                tmax_hot=float(tmax.reindex(hot).mean()), tmax_all=float(tmax.reindex(days).mean()))


manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'geometry'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am = manz.groupby('CUT').n_edad_60_mas.sum()
com = gpd.GeoDataFrame({'CUT': manz.CUT.values}, geometry=manz.to_crs(32719).geometry.buffer(40).values, crs=32719).dissolve('CUT')
com['geometry'] = com.geometry.buffer(-35)

rows, ficha = [], []
def figure(outs, fname, title):
    fig, axs = plt.subplots(len(outs), 3, figsize=(15, 5.2 * len(outs)), gridspec_kw={'width_ratios': [1, 1, 1.05], 'hspace': 0.35})
    axs = np.atleast_2d(axs)
    for i, (lab, (Y, desc)) in enumerate(outs.items()):
        R = analyse(Y)
        O, E, tot_c = R['O'], R['E'], R['total']
        level = tot_c / am.reindex(tot_c.index) / R['n_summers'] * 1000
        oe = O / E
        lo = stats.chi2.ppf(0.025, 2 * O) / 2 / E; hi = stats.chi2.ppf(0.975, 2 * (O + 1)) / 2 / E
        city = O.sum() / E.sum()
        yrs = f"{R['days'].min().year}–{R['days'].max().year} (sin 2020–22), {R['n_summers']} veranos"
        ficha.append(f"{lab}\n  datos: {desc}\n  período: {yrs}, nov–mar\n  casos en los veranos: {int(tot_c.sum()):,} | en días calurosos: {int(O.sum()):,} "
                     f"({len(R['hot'])} días; T máx media {R['tmax_hot']:.1f} °C vs {R['tmax_all']:.1f} °C en todos los días de verano)\n"
                     f"  exceso ciudad en días calurosos: O/E = {city:.3f} → {100 * (city - 1):+.1f}%\n"
                     f"  comunas con < {MIN_O} casos en días calurosos: {', '.join(NAMES[c] for c in O.index[O < MIN_O]) or 'ninguna'}")
        for c in O.index:
            rows.append(dict(desenlace=lab, comuna=NAMES[c], CUT=c, casos_verano=int(tot_c[c]), tasa_1000_AM_verano=level[c],
                             O_calor=int(O[c]), E_calor=E[c], OE=oe[c], OE_lo=lo[c], OE_hi=hi[c]))
        # (1) level
        g = com.join(level.rename('v'))
        g.plot(column='v', ax=axs[i, 0], cmap='Reds', edgecolor='#666666', lw=0.3, legend=True,
               legend_kwds={'shrink': 0.6, 'label': 'casos por 1.000 AM 60+ por verano'})
        axs[i, 0].set_title(f'{lab}\n(1) NIVEL: todos los días de verano', fontsize=10, loc='left'); axs[i, 0].set_axis_off()
        axs[i, 0].text(0.0, -0.04, f'{yrs}\n{int(tot_c.sum()):,} casos', transform=axs[i, 0].transAxes, fontsize=8.5, va='top')
        # (2) heat excess
        g = com.join(oe.rename('v')).join((O < MIN_O).rename('few'))
        g.plot(column='v', ax=axs[i, 1], cmap='RdBu_r', vmin=0.7, vmax=1.3, edgecolor='#666666', lw=0.3, legend=True,
               legend_kwds={'shrink': 0.6, 'label': 'O/E (1 = normal)'})
        g[g.few].plot(ax=axs[i, 1], facecolor='none', hatch='////', edgecolor='#444444', lw=0)
        axs[i, 1].set_title(f'(2) EXCESO en días calurosos\nciudad: {100 * (city - 1):+.1f}%', fontsize=10, loc='left'); axs[i, 1].set_axis_off()
        axs[i, 1].text(0.0, -0.04, f'{len(R["hot"])} días calurosos, {int(O.sum()):,} casos\nrayado: menos de {MIN_O} casos (no leer)',
                       transform=axs[i, 1].transAxes, fontsize=8.5, va='top')
        # (3) ranking with intervals
        s = oe.sort_values(); y = np.arange(len(s))
        ax = axs[i, 2]
        col = np.where(O.reindex(s.index) < MIN_O, '#bbbbbb', np.where(lo.reindex(s.index) > 1, '#c0392b', np.where(hi.reindex(s.index) < 1, '#2a78d6', '#555555')))
        ax.errorbar(s.values, y, xerr=[s - lo.reindex(s.index), hi.reindex(s.index) - s], fmt='none', ecolor='#cccccc', lw=1)
        ax.scatter(s.values, y, c=col, s=18, zorder=3)
        ax.axvline(1, color='k', lw=0.6); ax.axvline(city, color='#c0392b', lw=0.8, ls='--')
        ax.set_yticks(y); ax.set_yticklabels([NAMES[c] for c in s.index], fontsize=8.5)
        ax.set_xlabel('observado / esperado en días calurosos (IC 95%)', fontsize=8.5)
        ax.set_title('(3) Comunas ordenadas; rojo/azul = intervalo no toca el 1', fontsize=10, loc='left')
        ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(0.5, 1.6)
    fig.suptitle(title, fontsize=12, x=0.01, ha='left', y=0.995)
    fig.subplots_adjust(top=0.95 if len(outs) > 2 else 0.9, wspace=0.5)
    fig.savefig(OUT / fname, dpi=100, bbox_inches='tight'); plt.close(fig)


SECT = {'Oriente': [13132, 13114, 13115, 13123, 13113, 13120], 'Centro': [13101, 13106, 13108, 13127, 13126],
        'Norte': [13104, 13107, 13125, 13128], 'Poniente': [13124, 13103, 13117, 13119, 13102],
        'Sur': [13121, 13130, 13129, 13109, 13105, 13116, 13111, 13131, 13112, 13401], 'Suroriente': [13118, 13122, 13110, 13201]}
SEC_OF = {c: k for k, cs in SECT.items() for c in cs}
figure(OUT_D, 'atlas_muertes.png', 'Defunciones DEIS, residentes de 60+ en Gran Santiago: nivel y exceso en días calurosos (sin simulador)')
figure(OUT_U, 'atlas_urgencias.png', 'Atenciones de urgencia DEIS (SAPU/SAR/SUR), 65+: nivel y exceso en días calurosos (sin simulador)')
A = pd.DataFrame(rows); A.to_csv(OUT / 'atlas_deis_por_comuna.csv', index=False)
A['sector'] = A.CUT.map(SEC_OF)
sec_lines = []
for lab, g in A.groupby('desenlace', sort=False):
    S_ = g.groupby('sector')[['O_calor', 'E_calor']].sum()
    lo_ = stats.chi2.ppf(0.025, 2 * S_.O_calor) / 2 / S_.E_calor; hi_ = stats.chi2.ppf(0.975, 2 * (S_.O_calor + 1)) / 2 / S_.E_calor
    sec_lines.append(lab + ': ' + ' | '.join(f'{k} {100 * (r.O_calor / r.E_calor - 1):+.1f}% [{100 * (lo_[k] - 1):+.0f}, {100 * (hi_[k] - 1):+.0f}] (n={int(r.O_calor)})' for k, r in S_.iterrows()))
ficha.append('EXCESO POR SECTOR en días calurosos (IC 95%):\n' + '\n'.join(sec_lines))
txt = 'FICHA DE DATOS — atlas DEIS (descriptivo, sin simulador)\nDía caluroso: promedio de 3 días de T máx (ERA5-Land, celda centro) en el 10% más alto de los días de verano.\n\n' + '\n\n'.join(ficha)
(OUT / 'atlas_deis_ficha.txt').write_text(txt, encoding='utf-8')
print(txt)
