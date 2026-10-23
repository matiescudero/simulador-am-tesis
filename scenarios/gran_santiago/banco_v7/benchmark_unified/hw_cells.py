# Step 1 (system python): 500 m cell means of the traverse temperatures for each period
import geopandas as gpd, pandas as pd, numpy as np
from pathlib import Path
HW = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis\data\raw\heatwatch\traverses')
out = []
for p in ['am', 'af', 'pm']:
    g = gpd.read_file(HW / f'santiago-chile_{p}_trav.shp').to_crs(32719)
    g['cx'] = (g.geometry.x // 500) * 500 + 250; g['cy'] = (g.geometry.y // 500) * 500 + 250
    c = g.groupby(['cx', 'cy']).agg(t=('t_c', 'mean'), rh=('rh', 'mean'), n=('t_c', 'size')).reset_index()
    c = c[c.n >= 10]; c['periodo'] = p; out.append(c)
    print(p, 'puntos', len(g), '→ celdas con ≥10 puntos', len(c))
cells = pd.concat(out); cells.to_csv('hw_cells.csv', index=False)
