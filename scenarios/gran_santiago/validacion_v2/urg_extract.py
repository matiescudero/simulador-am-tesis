# -*- coding: utf-8 -*-
"""Extract primary-care emergency visits (SAPU/SAR/SUR) of the Metropolitan Region, 2010–2026, 65+ column, cause
groups 1 (total), 2/12/18 (respiratory/circulatory/trauma totals; cause labels checked per year), with the comuna of
the establishment (ID → comuna from the 2023–2026 files and the MINSAL establishment registry COD_ANT/COD_VIG)."""
import glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyodbc, geopandas as gpd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
EG = ROOT / 'data' / 'egresos'
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
TYPES = ('SAPU', 'SAR', 'SUR')
RM_PREFIX = ('09-', '10-', '11-', '12-', '13-', '14-')


def norm_cols(d):
    d = d.rename(columns=lambda c: c.replace('﻿', '').strip())
    low = {c.lower(): c for c in d.columns}
    ren = {low['idestablecimiento']: 'id', low['nestablecimiento']: 'nombre', low['idcausa']: 'idcausa', low['glosacausa']: 'glosa',
           low['fecha']: 'fecha', low['glosatipoestablecimiento']: 'tipo'}
    if 'col06' in low:
        ren[low['col06']] = 'm65'
    else:
        ren[[c for c in d.columns if '65' in c][0]] = 'm65'
    if 'codigocomuna' in low:
        ren[low['codigocomuna']] = 'comuna'
    d = d.rename(columns=ren)
    d['idcausa'] = pd.to_numeric(d.idcausa, errors='coerce')
    d['m65'] = pd.to_numeric(d.m65, errors='coerce').fillna(0)
    return d


frames = []
for y in range(2010, 2027):
    mdb = glob.glob(str(EG / f'urg_{y}' / '*.mdb'))
    csv = glob.glob(str(EG / f'urg_{y}' / '*.csv')) or glob.glob(str(EG / f'AtencionesUrgencia{y}.csv'))
    if mdb:
        cn = pyodbc.connect(r'DRIVER={Microsoft Access Driver (*.mdb, *.accdb)};DBQ=' + mdb[0])
        tab = [t.table_name for t in cn.cursor().tables(tableType='TABLE')][0]
        d = norm_cols(pd.read_sql(f'SELECT * FROM [{tab}]', cn))
    elif csv:
        d = norm_cols(pd.concat(pd.read_csv(csv[0], sep=';', encoding='latin-1', chunksize=1_000_000, low_memory=False)))
    else:
        continue
    d['id'] = d.id.astype(str).str.strip(); d['tipo'] = d.tipo.astype(str).str.strip()
    d = d[d.tipo.isin(TYPES) & d.idcausa.isin([1, 2, 12, 18])]
    if 'comuna' in d:
        d = d[(d.comuna // 1000 == 13) | d.id.str.startswith(RM_PREFIX)]
    else:
        d = d[d.id.str.startswith(RM_PREFIX) | d.id.str.match(r'^\d{6}$')]
    d['fecha'] = pd.to_datetime(d.fecha, dayfirst=True, errors='coerce')
    d['anio_archivo'] = y
    keep = ['id', 'nombre', 'tipo', 'idcausa', 'glosa', 'fecha', 'm65', 'anio_archivo'] + (['comuna'] if 'comuna' in d else [])
    frames.append(d[keep])
    print(y, len(d), 'filas | causas:', d.drop_duplicates('idcausa').set_index('idcausa').glosa.str.strip().to_dict(), flush=True)
U = pd.concat(frames)

# ── ID → comuna ──
idmap = U.dropna(subset=['comuna']).drop_duplicates('id').set_index('id').comuna.astype(int).to_dict()
reg = gpd.read_file(ROOT / 'data' / 'raw' / 'establecimientos_salud_gran_santiago.gpkg')
for _, r in reg.iterrows():
    for code in [r.COD_ANT, r.COD_VIG]:
        if pd.notna(code):
            k = str(code).strip().replace('.0', '')
            idmap.setdefault(k, int(r.COD_COM))
U['comuna_m'] = U.id.map(idmap)
U.loc[U['comuna'].notna(), 'comuna_m'] = U.loc[U['comuna'].notna(), 'comuna']
t = U[U.idcausa == 1].groupby('anio_archivo').apply(lambda g: pd.Series({
    'atenciones65': g.m65.sum(), '% con comuna': 100 * g.loc[g.comuna_m.notna(), 'm65'].sum() / max(g.m65.sum(), 1),
    'establecimientos': g.id.nunique(), 'sin comuna': g.loc[g.comuna_m.isna(), 'id'].nunique()}))
print(t.round(1).to_string())
print('ejemplos sin comuna:', U.loc[U.comuna_m.isna(), ['id', 'nombre']].drop_duplicates('id').head(15).values.tolist())
U.to_parquet(OUT / 'urgencias_rm_sapu_2010_2026.parquet')
