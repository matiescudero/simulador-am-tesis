# Protocolo prueba con Heat Watch Santiago 2024 (fijado 2026-09-28, ANTES de abrir los datos)

**Hipótesis (de las 9 estaciones SINCA):** en la tarde, la temperatura del aire a nivel de calle sigue la altitud con una pendiente cercana a −6,5 °C/km, y la LST no la predice.

## Datos
- Medición directa: los recorridos (traverses) de la tarde (af); también mañana (am) y atardecer (pm).
- Los mapas modelados (rasters) se usan después y aparte. No sirven para validar, porque son interpolaciones de los mismos recorridos.
- Altitud: SRTM 30 m, suavizada a ~150 m (igual que en las estaciones).
- LST: el compuesto Landsat de verano (10:30) ya descargado, suavizado a 300 m, y MODIS Aqua 13:30 de días calurosos.

## Unidad de análisis
- Promedio por celda de 500 m, para no inflar n con puntos consecutivos correlacionados de un mismo recorrido.
- Anomalía = T_celda − media de todas las celdas del mismo período (am/af/pm).
- Si los datos traen hora, antes se quita la deriva temporal dentro del recorrido restando la tendencia lineal de T contra la hora del período. Es lo que hace CAPA.

## Predicciones fijadas (tarde)
1. La pendiente de la regresión de la anomalía sobre la altitud (°C/km) está entre −4 y −9, con IC 95% que excluye 0.
2. La LST Landsat explica menos varianza que la altitud (R² menor), y no agrega a la altitud (ΔR² < 0,05 al sumarla).
3. La tasa fija −6,5 °C/km, sin ajuste, tiene menor RMSE que "sin nada" (la media).

## Secundario (sin predicción fijada, descriptivo)
- Mañana y atardecer.
- Qué otras variables del recorrido se asocian (copa de árboles, NDVI) una vez controlada la altitud. Exploratorio, se reporta como tal.

Se reporta todo, salga como salga.

## Nota de reproducción (6-oct-2026)
Las celdas (hw_cells*.csv) se regeneraron con hw_cells.py + hw_gee.py para las figuras del paper 1. Todos los resultados del test se reproducen exactos (pendiente, IC, R² altitud y LST, RMSE), salvo el R² de MODIS (0,32 vs 0,34). La lista original de días calurosos (hot_days.txt) no estaba guardada. Se redefinió como días dic–feb 2003–2025 con T_max ERA5-Seamless ≥ 30 °C (244 días); esto solo afecta el promedio de MODIS. En el paper se reporta el valor original (0,34).
