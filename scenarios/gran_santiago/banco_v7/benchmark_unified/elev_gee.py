import os, importlib.util
from pathlib import Path
for _pkg, _rel in (('rasterio', 'proj_data'), ('pyproj', 'proj_dir/share/proj')):
    _spec = importlib.util.find_spec(_pkg)
    if _spec is not None:
        _c = Path(_spec.origin).parent / _rel
        if (_c / 'proj.db').exists():
            os.environ['PROJ_LIB'] = os.environ['PROJ_DATA'] = str(_c); break
import ee, pandas as pd, numpy as np
from pyproj import Transformer
ee.Initialize(project='electric-cosine-314704')
p = pd.read_csv('elev_points.csv')
lon, lat = Transformer.from_crs('EPSG:32719', 'EPSG:4326', always_xy=True).transform(p.x.values, p.y.values)
dem = ee.Image('USGS/SRTMGL1_003').focal_mean(150, 'circle', 'meters').rename('elev')
out = np.full(len(p), np.nan)
B = 5000
for a in range(0, len(p), B):
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]), {'i': int(i)})
                               for i, x, y in zip(range(a, min(a + B, len(p))), lon[a:a + B], lat[a:a + B])])
    for f in dem.reduceRegions(fc, ee.Reducer.first().setOutputs(['elev']), scale=30).getInfo()['features']:
        out[f['properties']['i']] = f['properties'].get('elev', np.nan)
    if (a // B) % 10 == 0: print(a, flush=True)
p['elev'] = out; p.to_csv('elev_points_values.csv', index=False)
print('listo', int(np.isnan(out).sum()), 'sin valor')
