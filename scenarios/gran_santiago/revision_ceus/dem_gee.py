# -*- coding: utf-8 -*-
"""Download SRTM (USGS/SRTMGL1_003) smoothed with a 150-m circular focal mean — the same surface used for elev_route in
layer v7 (banco_v7/benchmark_unified/elev_gee.py) — for the study area, as a GeoTIFF (EPSG:4326, 30 m). Run in 'ox' env."""
import os, importlib.util, urllib.request
from pathlib import Path
for _pkg, _rel in (('rasterio', 'proj_data'), ('pyproj', 'proj_dir/share/proj')):
    _spec = importlib.util.find_spec(_pkg)
    if _spec is not None and (Path(_spec.origin).parent / _rel / 'proj.db').exists():
        os.environ['PROJ_LIB'] = os.environ['PROJ_DATA'] = str(Path(_spec.origin).parent / _rel); break
import ee
ee.Initialize(project='electric-cosine-314704')
OUT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis\data\raw\srtm_gs_focal150.tif')
region = ee.Geometry.Rectangle([-70.90, -33.72, -70.42, -33.28])
img = ee.Image('USGS/SRTMGL1_003').focal_mean(150, 'circle', 'meters').rename('elev').toFloat()
url = img.getDownloadURL({'region': region, 'scale': 30, 'crs': 'EPSG:4326', 'format': 'GEO_TIFF'})
tmp = OUT.with_suffix('.tmp'); urllib.request.urlretrieve(url, tmp); os.replace(tmp, OUT)
print('ok', OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')
