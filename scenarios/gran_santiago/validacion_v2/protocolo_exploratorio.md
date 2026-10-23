# Protocolo EXPLORATORIO (fijado 2026-10-01, antes de correr; ideado después de ver la validación v2)

Todo lo de aquí es exploratorio: sirve para generar hipótesis, no para validar. Período 2011–2026, sin 2020–2022, noviembre a marzo. 60+, residentes en las 34 comunas.

## Desenlaces (5)
- O1: muertes en "otro" lugar (ni casa ni hospital), causas naturales (lo más cercano a "fuera de casa").
- O2: circulatorias (DIAG1 I00–I99).
- O3: respiratorias (DIAG1 J00–J99).
- O4: deshidratación / renal aguda (E86, E87, N17 en DIAG1 o DIAG2).
- O5: circulatorias en "otro" lugar (muerte cardíaca súbita fuera de casa).

## Pruebas
**T: temporal**, serie de la ciudad, con los mismos modelos que la validación v2 (confusores, rezagos 0–2, LOSO por temporada).
- T1: ¿el índice principal agrega información sobre T_max? (F de M3 vs M1) — 5 pruebas.
- T2: lo mismo con el índice de umbral uniforme de 25 °C — 5 pruebas.
- Se reportan además RR por IQR y la mejora fuera de muestra.

**S: espacial agrupado** (para tener suficientes muertes).
- Comunas en tercios de k_c (exposición relativa simulada, como en la espacial v2).
- Panel tercio × edad × día. Confusores: efecto fijo de estrato + tendencia lineal por estrato + spline común de tiempo df=5 + spline de día de temporada df=4 + día de semana. Exposición: índice de ciudad × edad.
- S1: término índice_ciudad × tercio de k (1, 2, 3, centrado): ¿el efecto del calor crece con el tercio de exposición simulada? — 5 pruebas.
- S2: lo mismo con tercios de vulnerabilidad (comparador) — 5 pruebas.

**E: episodios de calor** (agrupación temporal; la idea de Matías).
- Días calurosos = índice de ciudad del día ≥ percentil 90 del período. Ventana = día caluroso + los 2 siguientes.
- Por comuna y edad, esperado = tasa diaria en los días fuera de ventana de la misma temporada × días de ventana. Razón O/E por comuna, estandarizada por edad (suma sobre edades).
- E1: correlación ponderada (por E) entre log(O/E) y k_c (34 comunas), con muertes totales (naturales).
- E2: lo mismo con muertes en "otro" lugar.
- E3/E4: E1 y E2 con vulnerabilidad en vez de k_c (comparador).

## Corrección por pruebas múltiples
24 pruebas en total (T1 5, T2 5, S1 5, S2 5, E 4). Se aplica Benjamini-Hochberg con tasa de falsos descubrimientos (FDR) del 10% y también Holm. Solo se considera "señal exploratoria" lo que sobreviva a BH. Se reportan todas las pruebas, con su p cruda y su p corregida.

Se reporta todo, salga como salga.
