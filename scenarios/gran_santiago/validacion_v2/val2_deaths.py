# Daily deaths 60+, natural causes, residents of the 34 comunas, 1997–2026: totals and by age group, sex and place of
# death; plus comuna × day counts (for the spatial analysis). Same filters as validation v1.
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
cols = ['FECHA_DEF', 'EDAD_TIPO', 'EDAD_CANT', 'COD_COMUNA', 'DIAG1', 'SEXO_NOMBRE', 'LUGAR_DEFUNCION']
parts = []
for f in ['DEFUNCIONES_FUENTE_DEIS_1990_2023_CIFRAS_OFICIALES.csv', 'DEFUNCIONES_FUENTE_DEIS_2024_2026_23062026.csv']:
    for ch in pd.read_csv(ROOT / 'data' / 'egresos' / f, encoding='latin-1', sep=';', usecols=cols, chunksize=500_000, dtype={'DIAG1': str}):
        parts.append(ch[(ch.EDAD_TIPO == 1) & (ch.EDAD_CANT >= 60) & ch.COD_COMUNA.isin(COMUNAS)])
d = pd.concat(parts)
d['fecha'] = pd.to_datetime(d.FECHA_DEF, errors='coerce')
dg = d.DIAG1.fillna('').str.upper()
d = d[(d.fecha.dt.year >= 1997) & ~dg.str[0].isin(list('STVWXY')) & ~dg.str[:3].isin(['U07', 'U09', 'U10'])]
d['age_g'] = pd.cut(d.EDAD_CANT, [60, 75, 85, 200], right=False, labels=['60-74', '75-84', '85+']).astype(str)
print('lugares de defunción:', d.LUGAR_DEFUNCION.value_counts().to_dict())
print('sexo:', d.SEXO_NOMBRE.value_counts().to_dict())
d['casa'] = d.LUGAR_DEFUNCION.astype(str).str.contains('Casa', case=False)
idx = pd.date_range('1997-01-01', d.fecha.max())
daily = d.groupby('fecha').size().rename('deaths').to_frame()
for g, s in d.groupby('age_g'):
    daily[f'deaths_{g}'] = s.groupby('fecha').size()
for g, s in d.groupby('SEXO_NOMBRE'):
    daily[f'deaths_sexo_{g}'] = s.groupby('fecha').size()
daily['deaths_casa'] = d[d.casa].groupby('fecha').size()
daily['deaths_no_casa'] = d[~d.casa].groupby('fecha').size()
daily = daily.reindex(idx).fillna(0); daily.index.name = 'fecha'
daily.to_parquet(OUT / 'muertes_diarias.parquet')
d.groupby(['COD_COMUNA', 'fecha']).size().rename('deaths').reset_index().to_parquet(OUT / 'muertes_comuna_dia.parquet')
print('días', len(daily), '| muertes', int(daily.deaths.sum()), '| columnas', list(daily.columns))
