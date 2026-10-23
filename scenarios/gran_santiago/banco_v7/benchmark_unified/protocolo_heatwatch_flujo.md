# Protocolo: Heat Watch dentro del flujo del modelo (fijado 2026-09-28, ANTES de correr)

Cuatro pruebas. Cada una con su criterio y su consecuencia en el modelo, decididos de antemano.

## P1. ¿El mapa de Heat Watch de un día representa los días calurosos típicos?
- Valor del mapa modelado (10 m, suavizado a 150 m) de cada período en las 9 estaciones SINCA, como anomalía respecto de la media de las 9. Contra la diferencia estación − ERA5 promediada en días calurosos 2003–2025 a la hora del período: am → 6–7 h, af → 15–16 h, pm → 19–20 h.
- Comparadores:
  - altitud con tasa fija −6,5 °C/km;
  - "sin nada" (media de las otras 8).
- Métrica: RMSE dejando una estación fuera (LOSO). El mapa de Heat Watch entra con pendiente ajustada en las otras 8 y también con pendiente fija 1 (sin ajuste).
- **Criterio:** si Heat Watch con pendiente 1 tiene menor RMSE LOSO que la altitud en la tarde, pasa a ser el campo espacial principal (interpolado por hora entre am/af/pm) y la altitud queda como robustez. Si no, al revés.

## P2. ¿Los árboles enfrían el aire a nivel de calle?
- Puntos del recorrido de la tarde. Copa de árboles (≥ 3 m) en un radio de ~50 m (ventana de 99 m del raster de 3 m).
- Diseño: efectos fijos por celda de 1 km (compara puntos dentro del mismo barrio) + altitud del punto (SRTM 150 m). Errores agrupados por celda de 1 km.
- Principal: coeficiente de copa (°C por 100% de copa). Sensibilidad: radios de ~30 m y ~100 m.
- **Criterio:** si el coeficiente es negativo con IC 95% que excluye 0, se usa en el escenario de arborización como ΔT_aire = coef × Δcopa_50m, además de la sombra. Si no, los árboles solo dan sombra y se declara.

## P3. ¿La temperatura corregida acierta el nivel en un día real (20-ene-2024)?
- ERA5 horario de ese día en el punto del sitio. Tres versiones:
  - (a) ERA5 crudo;
  - (b) ERA5 + sesgo horario SINCA;
  - (c) (b) + altitud −6,5 °C/km (en am y pm la tasa se aplica solo si está en 12–20 h, igual que el modelo).
- Contra la media de cada celda de 500 m de Heat Watch a las 6:30, 15:30 y 19:30.
- Métricas: sesgo medio, RMSE, correlación entre celdas.
- **Criterio:** la corrección se considera validada en nivel si |sesgo| de (b) < |sesgo| de (a) en la tarde.

## P4. ¿La humedad varía en el espacio lo suficiente para importar?
- Punto de rocío por punto (Magnus) desde T y HR de Heat Watch, promediado por celda de 500 m, en la tarde.
- Efecto sobre el WBGT: con Liljegren a las 15:30 del 20-ene-2024 (ERA5), variando solo el punto de rocío en ±1 DE entre celdas.
- **Criterio:** si la variación de WBGT por humedad (±1 DE) es < 0,2 °C, se mantiene el supuesto de punto de rocío uniforme. Si no, se evalúa incorporarlo.

Se reporta todo, salga como salga. Los análisis adicionales se marcan como exploratorios.
