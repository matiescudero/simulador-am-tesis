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
est = pd.read_csv('sinca_estaciones.csv', sep=';')
lon, lat = Transformer.from_crs('EPSG:32719', 'EPSG:4326', always_xy=True).transform(est.utm_e.values, est.utm_n.values)
fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]), {'codigo': c}) for a, b, c in zip(lon, lat, est.codigo)])
hot = [l.strip() for l in open('hot_days.txt') if l.strip()]
hot_ee = ee.List(hot)
is_hot = lambda col: col.filter(ee.Filter.inList('date', hot_ee))
summer = ee.Filter.calendarRange(12, 3, 'month')

def landsat(img):
    clear = img.select('QA_PIXEL').bitwiseAnd(0b11110).eq(0)
    return (img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).updateMask(clear).rename('v')
            .copyProperties(img, ['system:time_start']).set('date', img.date().format('YYYY-MM-dd')))
L89 = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
       .filterBounds(fc.geometry()).filter(summer).filter(ee.Filter.lt('CLOUD_COVER', 20)).map(landsat))
def modis(band, qc):
    def f(img):
        good = img.select(qc).bitwiseAnd(0b11).lt(2)          # LST produced (good or other quality)
        return img.select(band).multiply(0.02).subtract(273.15).updateMask(good).rename('v').copyProperties(img, ['system:time_start']).set('date', img.date().format('YYYY-MM-dd'))
    return ee.ImageCollection('MODIS/061/MYD11A1').filterBounds(fc.geometry()).filterDate('2003-01-01', '2026-01-01').filter(summer).map(f)
MD, MN = modis('LST_Day_1km', 'QC_Day'), modis('LST_Night_1km', 'QC_Night')
products = {
    'Landsat_verano (10:30)': (L89.filterDate('2019-12-01', '2025-04-01').median(), 30, 300),
    'Landsat_dias_calurosos (10:30)': (is_hot(L89).median(), 30, 300),
    'MODIS_tarde (13:30)': (MD.mean(), 1000, 0),
    'MODIS_tarde_dias_calurosos': (is_hot(MD).mean(), 1000, 0),
    'MODIS_noche (01:30)': (MN.mean(), 1000, 0),
}
print('escenas Landsat en días calurosos:', is_hot(L89).size().getInfo(), '| días MODIS calurosos:', is_hot(MD).size().getInfo(), flush=True)
rows = []
for name, (img, scale, rad) in products.items():
    im = img.focal_mean(rad, 'circle', 'meters') if rad else img
    vals = im.rename('v').sampleRegions(fc, scale=scale).getInfo()['features']
    d = {f['properties']['codigo']: f['properties'].get('v') for f in vals}
    rows.append(pd.Series(d, name=name))
    print(name, 'ok', flush=True)
pd.DataFrame(rows).T.to_csv('lst_alternativas_estaciones.csv')
print(pd.DataFrame(rows).T.round(1).to_string())
