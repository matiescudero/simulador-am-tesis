import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd, pyodbc
exec(open('eod_estival.py', encoding='utf-8').read().split('# R2')[0].split("print(f'60+ días")[0])
h = pd.read_sql('SELECT Hogar, DirCoordX AS x, DirCoordY AS y, NumVeh AS nveh FROM [Hogar]', cn)
manz = gpd.read_parquet(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis\data\processed\censo\manzanas_gran_santiago_sim.parquet')[['MANZENT', 'vuln_group', 'geometry']].to_crs(32719)
def with_vuln(d):
    d = d.merge(h, on='Hogar', how='left').dropna(subset=['x'])
    pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.x, d.y), crs='EPSG:24879').to_crs(32719)
    j = gpd.sjoin_nearest(pts, manz, how='inner', max_distance=50); return pd.DataFrame(j[~j.index.duplicated()])
N, S = with_vuln(normal), with_vuln(summer)
print(f'con manzana censal: normal n={len(N)}, verano n={len(S)}')
for g in ['alta', 'media', 'baja']:
    a, b = N[N.vuln_group == g], S[S.vuln_group == g]
    pa, pb = np.average(a.walks, weights=a.w), np.average(b.walks, weights=b.w)
    print(f'  vuln {g:5s}: normal {100*pa:.1f}% (n={len(a)}) | verano {100*pb:.1f}% (n={len(b)}) | razón verano/normal {pb/pa:.2f}')
for nm, d in [('normal', N), ('verano', S)]:
    print(f'  {nm}: % con auto en el hogar {100*np.average(d.nveh > 0, weights=d.w):.0f}%')
# who is surveyed in summer: are affluent under-represented (vacations)?
print('  distribución por vulnerabilidad (ponderada): normal', (N.groupby('vuln_group').w.sum() / N.w.sum()).round(2).to_dict(),
      '| verano', (S.groupby('vuln_group').w.sum() / S.w.sum()).round(2).to_dict())
