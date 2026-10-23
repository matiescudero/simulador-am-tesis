# Step 2 (ox env): elevation (SRTM, ~150 m) and MODIS Aqua hot-day LST at the cell centres
import os, importlib.util
from pathlib import Path
for _pkg, _rel in (('rasterio', 'proj_data'), ('pyproj', 'proj_dir/share/proj')):
    _spec = importlib.util.find_spec(_pkg)
    if _spec is not None:
        _c = Path(_spec.origin).parent / _rel
        if (_c / 'proj.db').exists():
            os.environ['PROJ_LIB'] = os.environ['PROJ_DATA'] = str(_c); break
import ee, pandas as pd
from pyproj import Transformer
ee.Initialize(project='electric-cosine-314704')
c = pd.read_csv('hw_cells.csv')[['cx', 'cy']].drop_duplicates().reset_index(drop=True)
lon, lat = Transformer.from_crs('EPSG:32719', 'EPSG:4326', always_xy=True).transform(c.cx.values, c.cy.values)
hot = [l.strip() for l in open('hot_days.txt') if l.strip()]
def modis(img):
    good = img.select('QC_Day').bitwiseAnd(0b11).lt(2)
    return img.select('LST_Day_1km').multiply(0.02).subtract(273.15).updateMask(good).set('date', img.date().format('YYYY-MM-dd'))
md = (ee.ImageCollection('MODIS/061/MYD11A1').filterDate('2003-01-01', '2026-01-01').map(modis)
      .filter(ee.Filter.inList('date', ee.List(hot))).mean().rename('modis'))
img = ee.Image('USGS/SRTMGL1_003').focal_mean(150, 'circle', 'meters').rename('elev').addBands(md)
rows = []
for a in range(0, len(c), 400):
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]), {'i': int(i)})
                               for i, x, y in zip(range(a, min(a + 400, len(c))), lon[a:a + 400], lat[a:a + 400])])
    rows += [f['properties'] for f in img.reduceRegions(fc, ee.Reducer.first(), scale=30).getInfo()['features']]
v = pd.DataFrame(rows).set_index('i').sort_index()
c['elev'], c['modis'] = v['elev'].values, v['modis'].values
c.to_csv('hw_cells_covars.csv', index=False); print('celdas únicas', len(c), '| sin altitud', int(c.elev.isna().sum()))
