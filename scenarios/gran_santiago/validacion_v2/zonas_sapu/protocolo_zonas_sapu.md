# Protocolo: chequeo previo de zonas SAPU/SAR (fijado 2026-10-21, ANTES de correr)

**Pregunta:** ¿vale la pena hacer la validación espacial con urgencias a una escala más fina que la comuna, usando como unidad el área de influencia de cada SAPU/SAR/SUR?

**Motivo:** al descomponer la carga simulada, solo el 8,5% de su variación por manzana está entre comunas y el 91,5% está dentro de ellas. A escala comunal el modelo predice poco más que "el oriente tiene ~25% menos carga". Si las áreas de los SAPU capturan parte de la variación interna de las comunas, la prueba espacial podría tener más información.

**Este chequeo NO estima ninguna asociación entre calor y urgencias.** Usa:
- el simulador;
- la ubicación de los establecimientos;
- de los datos de urgencias, solo los conteos y su variabilidad, para calcular el poder (modelo nulo, sin el índice de calor).

## Datos
- **Establecimientos:** capa IDE-MINSAL `ESTABLECIMIENTOS_12062026_DES` (12-jun-2026, WGS84).
  - Se enlaza con las bases de urgencias por código antiguo (`COD_ANT`), código vigente (`COD_VIG`) o, si no, por nombre dentro de la misma comuna.
  - Un "sitio" es un punto físico; los códigos que cambiaron con los años se agrupan en el mismo sitio (puntos a menos de 150 m).
- **Sitios incluidos:** SAPU/SAR/SUR de las 34 comunas con datos en ≥ 4 temporadas del período principal (nov–mar, 2011–2026, sin 2020–2022).
- **Área de influencia:**
  - **Principal:** cada manzana se asigna al sitio más cercano en línea recta (centroide).
  - **Variante:** el sitio más cercano dentro de la propia comuna, porque el SAPU suele estar ligado al CESFAM comunal.
- **Carga simulada:** carga por persona, promedio de las 18 corridas del modelo principal (6 días calurosos × 3 semillas, `mitigacion/arbolado/entrenamiento`).
  - k_a = (Σ carga de los caminantes del área / adultos mayores 60+ del área según el censo 2024) ÷ el mismo cociente para toda la ciudad.
  - Control: correlación entre el k comunal de estas 18 corridas y el k_c de la validación v2 (días calurosos 2011–2026).

## Medidas
1. **Variación:** DE ponderada (por adultos mayores) de log k entre áreas y entre comunas.
2. **Información nueva:** fracción de la varianza de log k entre áreas que queda dentro de las comunas.
3. **Confiabilidad:** se dividen los caminantes al azar en dos mitades, se calcula k_a en cada una y se corrigen con Spearman-Brown. Mide si las diferencias entre áreas son ruido del muestreo de agentes.
4. **Confusión:** correlación de k_a con la proporción de adultos mayores en manzanas de vulnerabilidad alta.
5. **Poder:**
   - Error estándar esperado de la pendiente de cada área con el modelo nulo cuasi-Poisson: temporada + spline del día de temporada (df = 4) + día de semana + feriados, sin el índice. Se usa la información de Fisher del índice.
   - Escenario generoso, "el simulador tiene razón": pendiente_a = pendiente media × k_a / media de k. Pendientes medias por DE del índice de ciudad (ya conocidas): total +0,0067; traumatismos +0,0383.
   - Pruebas, con 2.000 simulaciones cada una: (i) Q de heterogeneidad; (ii) meta-regresión de la pendiente sobre k (1 gl, unilateral, α = 0,05).
   - Lo mismo para las 34 comunas, calculado igual, como referencia.

## Criterios de decisión
- **C1, información nueva:** DE(log k) entre áreas ≥ 1,5 × la DE entre comunas, **y** ≥ 30% de esa varianza dentro de comunas, **y** confiabilidad ≥ 0,8.
- **C2, detectabilidad:** poder de la meta-regresión ≥ 50% en el escenario generoso, para el total o para traumatismos.
- **Si se cumplen C1 y C2:** se propone la validación con datos de salud, con un protocolo propio que el usuario aprueba antes de correr.
- **Si no:** se cierra la vía de urgencias por establecimiento y se reporta el motivo.

## Limitaciones fijadas de antemano
- Las personas no siempre van al establecimiento más cercano.
- La carga sale de 6 días y no de todo el período.
- Las aperturas y cierres de establecimientos cambian las áreas con el tiempo; se usa un mapa fijo.
- Las urgencias reflejan acceso además de daño (es una prueba de pendientes, no de niveles).
