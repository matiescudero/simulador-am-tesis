# EXPLORATORY (not in protocol): is the negative b~k relation explained by comuna age structure?
import numpy as np, pandas as pd, patsy, statsmodels.api as sm, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
fp = Path('val_deaths_comuna_age.parquet')
if not fp.exists():
    parts = []
    for f in ['DEFUNCIONES_FUENTE_DEIS_1990_2023_CIFRAS_OFICIALES.csv', 'DEFUNCIONES_FUENTE_DEIS_2024_2026_23062026.csv']:
        for ch in pd.read_csv(ROOT/'data'/'egresos'/f, encoding='latin-1', sep=';', usecols=['FECHA_DEF','EDAD_TIPO','EDAD_CANT','COD_COMUNA','DIAG1'], chunksize=500_000, dtype={'DIAG1': str}):
            parts.append(ch[(ch.EDAD_TIPO == 1) & (ch.EDAD_CANT >= 60) & ch.COD_COMUNA.isin(COMUNAS)])
    dd = pd.concat(parts); dd['fecha'] = pd.to_datetime(dd.FECHA_DEF, errors='coerce')
    dg = dd.DIAG1.fillna('').str.upper()
    dd = dd[(dd.fecha.dt.year >= 1997) & ~dg.str[0].isin(list('STVWXY')) & ~dg.str[:3].isin(['U07','U09','U10'])]
    dd['age_g'] = pd.cut(dd.EDAD_CANT, [60, 75, 85, 200], right=False, labels=['60-74','75-84','85+']).astype(str)
    dd.groupby(['COD_COMUNA','age_g','fecha']).size().rename('deaths').reset_index().to_parquet(fp)
dca = pd.read_parquet(fp)
B = pd.read_csv('val_spatial_comunas.csv').set_index('c')
share85 = dca[dca.fecha.dt.year >= 2015].pivot_table(index='COD_COMUNA', columns='age_g', values='deaths', aggfunc='sum')
share85 = (share85['85+'] / share85.sum(1)).reindex(B.index)
print('corr(k, % muertes 85+):', round(np.corrcoef(B.k, share85)[0, 1], 2), '| corr(b, % 85+):', round(np.corrcoef(B.b, share85)[0, 1], 2))
# per comuna × age RR on the same days / exposure
v = pd.read_parquet('val_data.parquet')
days = v[(v.T_max >= 26) & (v.T_max <= 38) & ~v.index.year.isin([2020, 2021, 2022])].index
import importlib.util
full = pd.read_parquet('val_data.parquet')
# city index lag02 recomputed as in the spatial script is proportional to the temporal index; use the temporal one
idx = full['index'].reindex(pd.date_range(full.index.min(), full.index.max())).rolling(3, min_periods=3).mean()
days = days[idx.loc[days].notna()]
fam = sm.families.Poisson()
for g in ['60-74', '75-84', '85+']:
    rows = []
    for c in COMUNAS:
        s = dca[(dca.COD_COMUNA == c) & (dca.age_g == g)].set_index('fecha').deaths.reindex(days, fill_value=0)
        D = pd.DataFrame({'deaths': s.values, 'idx': idx.loc[days].values}, index=days)
        D['season'] = np.where(D.index.month >= 11, D.index.year + 1, D.index.year)
        D['dos'] = (D.index.values - pd.to_datetime((D.season - 1).astype(str) + '-11-01').values).astype('timedelta64[D]').astype(int)
        D['t'] = (D.index - D.index.min()).days; D['dow'] = D.index.dayofweek
        X = patsy.dmatrix('cr(t, df=10) + cr(dos, df=4) + C(dow) + idx', D, return_type='dataframe')
        f = sm.GLM(D.deaths.values, X, family=fam).fit(scale='X2')
        rows.append(dict(c=c, b=10 * f.params['idx'], se=10 * f.bse['idx']))
    R = pd.DataFrame(rows).set_index('c'); R['k'] = B.k
    m = sm.WLS(R.b, sm.add_constant((R.k - R.k.mean()) / R.k.std()), weights=1 / R.se**2).fit()
    print(f'{g}: pendiente log RR ~ k (por DE) = {m.params["k"]:+.4f} [{m.conf_int().loc["k",0]:+.4f}, {m.conf_int().loc["k",1]:+.4f}] p={m.pvalues["k"]:.3f}')
