# Daily deaths 60+ natural causes by comuna of residence × age group (60–74, 75–84, 85+), 1997–2026.
from pathlib import Path
import pandas as pd
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
COMUNAS = list(range(13101, 13133)) + [13201, 13401]
parts = []
for f in ['DEFUNCIONES_FUENTE_DEIS_1990_2023_CIFRAS_OFICIALES.csv', 'DEFUNCIONES_FUENTE_DEIS_2024_2026_23062026.csv']:
    for ch in pd.read_csv(ROOT / 'data' / 'egresos' / f, encoding='latin-1', sep=';', usecols=['FECHA_DEF', 'EDAD_TIPO', 'EDAD_CANT', 'COD_COMUNA', 'DIAG1'],
                          chunksize=500_000, dtype={'DIAG1': str}):
        parts.append(ch[(ch.EDAD_TIPO == 1) & (ch.EDAD_CANT >= 60) & ch.COD_COMUNA.isin(COMUNAS)])
d = pd.concat(parts)
d['fecha'] = pd.to_datetime(d.FECHA_DEF, errors='coerce')
dg = d.DIAG1.fillna('').str.upper()
d = d[(d.fecha.dt.year >= 1997) & ~dg.str[0].isin(list('STVWXY')) & ~dg.str[:3].isin(['U07', 'U09', 'U10'])]
d['edad'] = pd.cut(d.EDAD_CANT, [60, 75, 85, 200], right=False, labels=['60-74', '75-84', '85+']).astype(str)
g = d.groupby(['COD_COMUNA', 'edad', 'fecha']).size().rename('deaths').reset_index()
g.to_parquet(OUT / 'muertes_comuna_edad_dia.parquet')
print(len(g), 'filas;', int(g.deaths.sum()), 'muertes')
