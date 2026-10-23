# -*- coding: utf-8 -*-
"""Temporal validation models, exactly as fixed in protocolo_validacion_temporal.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

SP = Path(__file__).parent
d = pd.read_parquet(SP / 'val_data.parquet')
full = d.reindex(pd.date_range(d.index.min(), d.index.max()))
for v in ['T_max', 'index', 'wbgt_max']:
    full[f'{v}_l02'] = full[v].rolling(3, min_periods=3).mean()
d = full.loc[d.index]
d['season'] = np.where(d.index.month >= 11, d.index.year + 1, d.index.year)
d['dos'] = (d.index.values - pd.to_datetime((d.season - 1).astype(str) + '-11-01').values).astype('timedelta64[D]').astype(int)
d['t'] = (d.index - d.index.min()).days
d['dow'] = d.index.dayofweek
d = d[~d.index.year.isin([2020, 2021, 2022])].dropna(subset=['T_max_l02', 'index_l02', 'wbgt_max_l02'])

CONF = 'cr(t, df=10) + cr(dos, df=4) + C(dow)'
TERMS = {'M0': '', 'M1': ' + cr(T_max_l02, df=3)', 'M1L': ' + T_max_l02', 'M2': ' + index_l02',
         'M3': ' + cr(T_max_l02, df=3) + index_l02', 'M4': ' + cr(wbgt_max_l02, df=3)'}


def analyse(df, outcome='deaths', label=''):
    X = {k: patsy.dmatrix(CONF + v, df, return_type='dataframe') for k, v in TERMS.items()}  # basis on all rows (exposure only)
    y = df[outcome].values
    fits = {k: sm.GLM(y, X[k], family=sm.families.Poisson()).fit(scale='X2') for k in X}
    # LOSO-CV Poisson deviance
    fam = sm.families.Poisson()
    cv = {k: 0.0 for k in X}
    for s in df.season.unique():
        tr, te = (df.season != s).values, (df.season == s).values
        for k in X:
            f = sm.GLM(y[tr], X[k].values[tr], family=fam).fit()
            mu = f.predict(X[k].values[te])
            cv[k] += fam.deviance(y[te], mu)
    b, se = fits['M2'].params['index_l02'], fits['M2'].bse['index_l02']
    iqr = np.subtract(*np.percentile(df.index_l02, [75, 25]))
    D1, D3 = fits['M1'].deviance, fits['M3'].deviance
    F = (D1 - D3) / fits['M3'].scale
    pF = stats.f.sf(F, 1, fits['M3'].df_resid)
    rr = lambda z: np.exp(z)
    print(f'\n===== {label} | outcome={outcome} | n días={len(df)} | temporadas={df.season.nunique()} =====')
    print(f'M2: RR por IQR del índice ({iqr:.2f}) = {rr(b*iqr):.4f} [{rr((b-1.96*se)*iqr):.4f}, {rr((b+1.96*se)*iqr):.4f}]'
          f' | RR por 10 unidades = {rr(10*b):.4f} [{rr(10*(b-1.96*se)):.4f}, {rr(10*(b+1.96*se)):.4f}] | p={fits["M2"].pvalues["index_l02"]:.2g}')
    print(f'F (M3 vs M1: índice sobre spline de T_max) = {F:.2f}, p = {pF:.3g}; dispersión={fits["M3"].scale:.2f}')
    print('Mejora de desviación vs M0 (en muestra | LOSO-CV):')
    for k in X:
        print(f'   {k:4s}  {fits["M0"].deviance - fits[k].deviance:8.1f}  |  {cv["M0"] - cv[k]:8.1f}')
    return fits


prim = d[(d.T_max >= 26) & (d.T_max <= 38)]
analyse(prim, 'deaths', 'PRINCIPAL: días en dominio')
for g in ['60-74', '75-84', '85+']:
    analyse(prim, f'deaths_{g}', f'SECUNDARIO edad {g}')
analyse(d, 'deaths', 'SENSIBILIDAD: todos los días de verano')
