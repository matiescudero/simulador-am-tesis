# Consistent reanalysis series: Open-Meteo 'era5_seamless' (ERA5-Land T/RH + ERA5 wind/radiation), hourly UTC, site point.
import json, time, urllib.request, pandas as pd
frames = []
for y0 in range(1996, 2027, 4):
    y1 = min(y0 + 3, 2026)
    end = f'{y1}-12-31' if y1 < 2026 else '2026-06-30'
    url = ('https://archive-api.open-meteo.com/v1/archive?latitude=-33.45&longitude=-70.65'
           f'&start_date={y0}-01-01&end_date={end}&models=era5_seamless'
           '&hourly=temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_10m&timezone=GMT')
    j = json.load(urllib.request.urlopen(url, timeout=300))
    frames.append(pd.DataFrame(j['hourly']))
    print(y0, y1, 'ok | celda', j.get('latitude'), j.get('longitude'), 'elev', j.get('elevation'), flush=True)
    time.sleep(1)
h = pd.concat(frames); h['time_utc'] = pd.to_datetime(h.time); h = h.drop(columns='time')
h.to_parquet('era5s_hourly_utc_1996_2026.parquet')
print(len(h), h.time_utc.min(), h.time_utc.max(), '| nulos:', h.isna().sum().to_dict())
