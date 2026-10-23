# Protocolo: revisión CEUS, ronda 2

**Fijado el 8-oct-2026, ANTES de evaluar.** Especificación: `TESIS/DATOS/CEUS_revision_round2_for_Claude_Code.md`. Todo es **sensibilidad o validación**, no pre-registro original. Se reporta todo, salga como salga.

## R2.1: presupuesto de recurso de copa equivalente
- **Costo por tramo:** C_e = L_e × max(0; 0,50 − s_e), en "km de déficit de copa" (km-copa). Es un proxy de esfuerzo, no un costo monetario.
- **Total elegible:** 6.667,8 km-copa (15.275 km de tramos con copa < 50%).
- **Presupuestos:** 0,75%, 1,5% y 3,0% del total (50, 100 y 200 km-copa). Se eligieron por comparabilidad de escala con 100/200/400 km de calle: la regla de flujo usa 0,74/1,47/2,92% con esos largos. La decisión se tomó mirando solo el costo de las selecciones, no su desempeño.
- **Selección:** se mantiene el ranking de cada regla; se acumula C_e y se corta en el presupuesto (prefijo; el tramo que excedería y los siguientes no entran). Misma regla para todas.
- **Reglas evaluadas:** flujo, simulador, híbridas λ = 1, 3 y 10, las 6 SR, estático por zona, vulnerabilidad por zona, sin árboles y aleatorio 1–3. Modelo principal, días de prueba, 3 semillas.
- **Criterio:** el resultado central se mantiene si flujo ≥ 2 × la mejor regla estática o SR al mayor presupuesto.

## R2.2: medida alternativa de disparidad
D_HL = carga por adulto mayor en manzanas de vulnerabilidad alta ÷ carga por adulto mayor en manzanas de vulnerabilidad baja (terciles existentes). Se agregan también el % de reducción de la carga por grupo (baja, media, alta).

**Criterio:** "la híbrida domina a la estática en ambos objetivos" se mantiene solo si, con D_HL, la híbrida λ=3 también queda en una disparidad menor o igual que la estática por zona.

## R2.3: validación fuera de muestra con la EOD 2012
- **Diseño:** 5 pliegues por **hogar**, semilla 2026, con factores de expansión. Personas 60+ ubicadas a ≤ 50 m de una manzana (como el modelo).
- **A. Participación:** el logit de acceso (misma especificación) se ajusta en 4 pliegues y se evalúa en el retenido. Métricas:
  - Brier;
  - calibración por deciles;
  - % que camina, observado vs predicho: total, por tramo de edad, por grupo de vulnerabilidad, por auto y por comuna.
- **B. Distribuciones:** propósito (distancia de variación total), distancia en línea recta (Wasserstein, mediana, IQR) y hora de salida (distancia de variación total por hora), entrenamiento vs retenido.
- **C. Geografía de destinos:** para cada viaje a pie retenido (origen observado, propósito observado):
  - se sortea una distancia objetivo de la tabla del entrenamiento y se elige el destino del modelo (la instalación de ese propósito más cercana al objetivo);
  - métricas fijadas: Spearman y CPC de los flujos O-D comuna × comuna; Spearman y CPC del conteo de destinos en celdas de 1 km; % de viajes dentro de la misma comuna (observado vs simulado); Wasserstein de la distancia.
  - Referencia: "instalación más cercana del propósito".
- **Advertencia:** valida la estructura del generador con la EOD 2012; no prueba que la conducta de 2012 sea la de 2024 ni valida rutas.

## R2.4: registro de condiciones de robustez
Un CSV generado que alimenta la figura y las cifras: 13 condiciones = principal + 3 campos + 4 métricas + 2 conductas + 2 movilidades.

## R2.5: nombre del índice estático
El índice por zona no tiene término térmico (z(1−NDVI) + z(%60+) + z(vulnerabilidad)). Se renombra "static vulnerability–greenness index" (opción B del brief).

## R2.6: diagnóstico del ruido de rutas
σ = 0,3 (no 0,32) fue un valor **heurístico** fijado en la ronda 1, sin fuente ni calibración. Se reporta la distribución de la razón de desvío (largo de la ruta perturbada ÷ largo de la ruta más corta) por par O-D.

## Resultados (agregados DESPUÉS de correr; ver revision2_summary.md)
- **R2.1:** criterio SÍ. Con 3% del déficit (200 km-copa): flujo 9,48% vs mejor SR 2,40% (razón 3,95).
- **R2.2:** criterio SÍ. D_HL de la híbrida λ=3 = 1,10, menor que el estático por zona (1,19).
- **R2.3:**
  - participación calibrada en el agregado y por grupo; discriminación individual débil;
  - distribuciones dentro del ruido muestral;
  - la geografía de destinos se reproduce a escala de distancia y de comuna, pero solo moderadamente a 1 km.
- **R2.4:** 12 condiciones (no 13).
- **R2.5:** índice renombrado.
- **R2.6:** σ = 0,3 heurístico; desvío mediano +2,3%.
