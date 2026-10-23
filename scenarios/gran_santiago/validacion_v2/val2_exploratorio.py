# -*- coding: utf-8 -*-
"""Exploratory analyses, exactly as fixed in protocolo_exploratorio.md (24 tests, BH-FDR 10% + Holm)."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
AGES = ['60-74', '75-84', '85+']
OUTS = ['O1_otro_lugar', 'O2_circulatorio', 'O3_respiratorio', 'O4_deshidrat_renal', 'O5_circ_otro_lugar']
fam = sm.families.Poisson()

# ── deaths by outcome × comuna × age × day ──
fp = V / 'muertes_exploratorio.parquet'
if not fp.exists():
    parts = []
    for f in ['DEFUNCIONES_FUENTE_DEIS_1990_2023_CIFRAS_OFICIALES.csv', 'DEFUNCIONES_FUENTE_DEIS_2024_2026_23062026.csv']:
        for ch in pd.read_csv(ROOT / 'data' / 'egresos' / f, encoding='latin-1', sep=';', chunksize=500_000, dtype=str,
                              usecols=['FECHA_DEF', 'EDAD_TIPO', 'EDAD_CANT', 'COD_COMUNA', 'DIAG1', 'DIAG2', 'LUGAR_DEFUNCION']):
            ch = ch[(ch.EDAD_TIPO == '1') & (pd.to_numeric(ch.EDAD_CANT, errors='coerce') >= 60)
                    & pd.to_numeric(ch.COD_COMUNA, errors='coerce').isin(COMUNAS)]
            parts.append(ch)
    d = pd.concat(parts)
    d['fecha'] = pd.to_datetime(d.FECHA_DEF, errors='coerce'); d = d[d.fecha >= '2010-11-01']
    d1, d2 = d.DIAG1.fillna('').str.upper(), d.DIAG2.fillna('').str.upper()
    natural = ~d1.str[0].isin(list('STVWXY')) & ~d1.str[:3].isin(['U07', 'U09', 'U10'])
    otro = d.LUGAR_DEFUNCION.eq('Otro')
    flags = {'O1_otro_lugar': natural & otro, 'O2_circulatorio': d1.str[0].eq('I'), 'O3_respiratorio': d1.str[0].eq('J'),
             'O4_deshidrat_renal': natural & (d1.str[:3].isin(['E86', 'E87', 'N17']) | d2.str[:3].isin(['E86', 'E87', 'N17'])),
             'O5_circ_otro_lugar': d1.str[0].eq('I') & otro, 'total_natural': natural}
    d['c'] = pd.to_numeric(d.COD_COMUNA).astype(int)
    d['edad'] = pd.cut(pd.to_numeric(d.EDAD_CANT), [60, 75, 85, 200], right=False, labels=AGES).astype(str)
    for k, m in flags.items():
        d[k] = m.astype(int)
    d.groupby(['c', 'edad', 'fecha'])[list(flags)].sum().reset_index().to_parquet(fp)
M = pd.read_parquet(fp)

# ── exposure (principal and uniform 25 °C), city and comuna ──
E = pd.concat([pd.read_parquet(f, columns=['fecha', 'CUT', 'heat_load', 'dm_25.0']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am_c = manz.groupby('CUT').n_edad_60_mas.sum()
vuln_c = manz.groupby('CUT').apply(lambda x: np.average(x.vuln_group == 'alta', weights=x.n_edad_60_mas + 1e-9))
cal = None
def city_series(col):
    s = E.groupby('fecha')[col].sum() / am_c.sum()
    return s
idx = {'principal': city_series('heat_load'), 'u25': city_series('dm_25.0')}
cal = pd.date_range(idx['principal'].index.min(), idx['principal'].index.max())
lag = {k: v.reindex(cal).rolling(3, min_periods=3).mean() for k, v in idx.items()}
ec = E.groupby(['fecha', 'CUT']).heat_load.sum().unstack() / am_c
ec_l = ec.reindex(cal).rolling(3, min_periods=3).mean()
days = lag['principal'].dropna().index
days = days[days.month.isin([11, 12, 1, 2, 3]) & ~days.year.isin([2020, 2021, 2022]) & (days.year >= 2011)]
hot = days[lag['principal'].loc[days] >= lag['principal'].loc[days].quantile(0.9)]
k_c = ec_l.loc[hot].mean() / lag['principal'].loc[hot].mean()
T_max = E.groupby('fecha').size().index.to_series()  # placeholder index
tm = pd.concat([pd.read_parquet(f, columns=['fecha', 'T_max']) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))]).groupby('fecha').T_max.first()
tm_l = tm.reindex(cal).rolling(3, min_periods=3).mean()
print(f'días {len(days)} | días calurosos (P90) {len(hot)} | muertes por desenlace en el período:',
      {o: int(M[M.fecha.isin(days)][o].sum()) for o in OUTS})
tests = []

# ── T: temporal ──
city = M[M.fecha.isin(days)].groupby('fecha')[OUTS].sum().reindex(days).fillna(0)
city['T_max_l02'] = tm_l.loc[days].values
for k in lag:
    city[f'idx_{k}'] = lag[k].loc[days].values
city['season'] = np.where(city.index.month >= 11, city.index.year + 1, city.index.year)
city['dos'] = (city.index.values - pd.to_datetime((city.season - 1).astype(str) + '-11-01').values).astype('timedelta64[D]').astype(int)
city['t'] = (city.index - city.index.min()).days
city['dow'] = city.index.dayofweek
CONF = 'cr(t, df=5) + cr(dos, df=4) + C(dow)'
for k, test in [('principal', 'T1'), ('u25', 'T2')]:
    for o in OUTS:
        Xs = {m: patsy.dmatrix(CONF + t, city, return_type='dataframe') for m, t in
              {'M0': '', 'M1': ' + cr(T_max_l02, df=3)', 'M3': f' + cr(T_max_l02, df=3) + idx_{k}', 'M2': f' + idx_{k}'}.items()}
        y = city[o].values
        f = {m: sm.GLM(y, X, family=fam).fit(scale='X2') for m, X in Xs.items()}
        cv = {m: 0.0 for m in Xs}
        for s_ in city.season.unique():
            tr, te = (city.season != s_).values, (city.season == s_).values
            for m, X in Xs.items():
                g = sm.GLM(y[tr], X.values[tr], family=fam).fit()
                cv[m] += fam.deviance(y[te], g.predict(X.values[te]))
        F = (f['M1'].deviance - f['M3'].deviance) / f['M3'].scale
        p = stats.f.sf(F, 1, f['M3'].df_resid)
        b, se = f['M2'].params[f'idx_{k}'], f['M2'].bse[f'idx_{k}']
        iqr = np.subtract(*np.percentile(city[f'idx_{k}'], [75, 25]))
        tests.append(dict(prueba=test, desenlace=o, indice=k, estad=f'RR_IQR {np.exp(b*iqr):.3f} [{np.exp((b-1.96*se)*iqr):.3f}, {np.exp((b+1.96*se)*iqr):.3f}]; '
                          f'mejora CV vs T_max: {cv["M0"]-cv["M3"]:.1f} vs {cv["M0"]-cv["M1"]:.1f}', p=p))
        print(tests[-1], flush=True)

# ── S: spatial by terciles ──
terc_k = pd.qcut(k_c.rank(method='first'), 3, labels=[1, 2, 3]).astype(int)
terc_v = pd.qcut(vuln_c.reindex(k_c.index).rank(method='first'), 3, labels=[1, 2, 3]).astype(int)
for test, terc in [('S1', terc_k), ('S2', terc_v)]:
    Mg = M[M.fecha.isin(days)].copy(); Mg['g'] = Mg.c.map(terc)
    pan = Mg.groupby(['g', 'edad', 'fecha'])[OUTS].sum()
    pan = pan.reindex(pd.MultiIndex.from_product([[1, 2, 3], AGES, days], names=['g', 'edad', 'fecha']), fill_value=0).reset_index()
    pan['idx'] = lag['principal'].reindex(pan.fecha).values / lag['principal'].loc[days].std()
    pan['gz'] = pan.g - 2
    pan['s'] = pan.g.astype(str) + '_' + pan.edad
    pan['season'] = np.where(pan.fecha.dt.month >= 11, pan.fecha.dt.year + 1, pan.fecha.dt.year)
    pan['dos'] = (pan.fecha - pd.to_datetime((pan.season - 1).astype(str) + '-11-01')).dt.days
    pan['t'] = (pan.fecha - pan.fecha.min()).dt.days / 365.25
    pan['dow'] = pan.fecha.dt.dayofweek
    for o in OUTS:
        X = patsy.dmatrix('C(s) + C(s):t + cr(t, df=5) + cr(dos, df=4) + C(dow) + idx:C(edad) + idx:gz', pan, return_type='dataframe')
        f = sm.GLM(pan[o].values, X, family=fam).fit(scale='X2')
        b, se, p = f.params['idx:gz'], f.bse['idx:gz'], f.pvalues['idx:gz']
        tests.append(dict(prueba=test, desenlace=o, indice='principal',
                          estad=f'cambio del log RR por tercio {b:+.4f} (se {se:.4f}); RR por DE en tercio medio ≈ {np.exp(f.params[[c for c in f.params.index if c.startswith("idx:C(edad)")]].mean()):.3f}', p=p))
        print(tests[-1], flush=True)

# ── E: heat episodes ──
win = set()
for h in hot:
    for k_ in range(3):
        win.add(h + pd.Timedelta(days=k_))
Md = M[M.fecha.isin(days)].copy()
Md['win'] = Md.fecha.isin(win)
Md['season'] = np.where(Md.fecha.dt.month >= 11, Md.fecha.dt.year + 1, Md.fecha.dt.year)
ndays = pd.Series(days).to_frame('fecha').assign(season=lambda x: np.where(x.fecha.dt.month >= 11, x.fecha.dt.year + 1, x.fecha.dt.year),
                                                  win=lambda x: x.fecha.isin(win)).groupby(['season', 'win']).size().unstack(fill_value=0)
for test, o, mod, modname in [('E1', 'total_natural', k_c, 'k'), ('E2', 'O1_otro_lugar', k_c, 'k'),
                              ('E3', 'total_natural', vuln_c.reindex(k_c.index), 'vuln'), ('E4', 'O1_otro_lugar', vuln_c.reindex(k_c.index), 'vuln')]:
    g = Md.groupby(['c', 'edad', 'season', 'win'])[o].sum().unstack(fill_value=0)
    g.columns = ['out', 'in'] if list(g.columns) == [False, True] else g.columns
    nd = ndays.reindex(g.index.get_level_values('season')).values
    rate_out = g['out'].values / np.maximum(nd[:, 0], 1)
    exp_in = rate_out * nd[:, 1]
    oe = pd.DataFrame({'O': g['in'].values, 'E': exp_in}, index=g.index).groupby(level='c').sum()
    oe = oe[oe.E > 0]
    ratio = np.log(np.maximum(oe.O, 0.5) / oe.E)
    x = mod.reindex(oe.index)
    w = oe.E
    xm, ym = np.average(x, weights=w), np.average(ratio, weights=w)
    r = np.sum(w * (x - xm) * (ratio - ym)) / np.sqrt(np.sum(w * (x - xm) ** 2) * np.sum(w * (ratio - ym) ** 2))
    n = len(oe); tstat = r * np.sqrt((n - 2) / (1 - r ** 2)); p = 2 * stats.t.sf(abs(tstat), n - 2)
    tests.append(dict(prueba=test, desenlace=o, indice=f'modificador {modname}',
                      estad=f'r ponderada {r:+.2f} (n={n}); O/E global {oe.O.sum() / oe.E.sum():.3f}', p=p))
    print(tests[-1], flush=True)

R = pd.DataFrame(tests)
R['p_BH'] = multipletests(R.p, method='fdr_bh')[1]
R['p_Holm'] = multipletests(R.p, method='holm')[1]
R['señal_exploratoria_BH10'] = R.p_BH < 0.10
R.to_csv(V / 'resultados_exploratorio.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_colwidth', 120)
print(R.to_string(index=False))
