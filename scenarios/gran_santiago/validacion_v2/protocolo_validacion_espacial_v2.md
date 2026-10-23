# Protocolo validación espacial v2 (fijado 2026-10-01, ANTES de correr)

**Pregunta:** ¿las comunas donde el simulador asigna más exposición al calor por adulto mayor muestran un mayor aumento de la mortalidad de 60+ en los días calurosos, comparando personas del MISMO grupo de edad?

## Qué cambia respecto de la v1
- **Exposición:** simulador directo (no emulador), modelo principal (`SimConfig.principal()`), clima ERA5-Seamless corregido, sin el salto de 2017.
- **Período principal: 2011–2026** (sin 2020–2022). Justificación a priori: el modelo usa EOD 2012, censo 2024 y capas actuales. Este período no se ha mirado en ningún análisis espacial. El período completo 1997–2026 se reporta como secundario.
- **Confusión por edad (lo que anuló la v1):** el desenlace se separa por grupo de edad (60–74, 75–84, 85+) y se compara cada grupo consigo mismo entre comunas. Se permite que el efecto del calor difiera por edad.

## Datos
- Muertes diarias de 60+ por causas naturales por comuna de residencia × grupo de edad (34 × 3 estratos), noviembre a marzo.
- Exposición, con rezagos 0–2:
  - índice comunal = Σ heat_load de los caminantes de la comuna / adultos mayores 60+ de la comuna (censo 2024);
  - índice de ciudad = lo mismo para toda el área.
- k_c = índice comunal / índice de ciudad, promediado en el 10% de días más calurosos (según el índice de ciudad) del período.
- vuln_c = % de adultos mayores en manzanas de vulnerabilidad alta.

## Test A (principal): modelo conjunto estrato × día
- Cuasi-Poisson.
- Confusores: efecto fijo de estrato (comuna × edad) × spline de tiempo (df=5) + spline de día de temporada (df=4) + día de semana.
- Modelos:
  - A1: índice_ciudad × edad (misma exposición en todas las comunas; efecto distinto por edad).
  - A2: índice_comunal × edad (exposición espacial del simulador; mismo número de parámetros que A1).
  - A3: A1 + índice_ciudad × vuln_z (la vulnerabilidad modifica el efecto).
  - A4: A3 + índice_ciudad × k_z.
- **Criterios:**
  1. La distribución espacial aporta si la desviación de A2 < A1, en muestra Y fuera de muestra (LOSO por temporada; nivel de cada estrato reajustado en la temporada excluida, igual para todos los modelos).
  2. Aporta más allá de la vulnerabilidad si en A4 el coeficiente de k_z es > 0 con p < 0,05.

## Test B (complementario): meta-regresión
- Por estrato (comuna × edad): RR por rango intercuartil del índice de ciudad, con los confusores de la validación temporal.
- Regresión ponderada (1/se²) de log RR sobre k_c, con efectos fijos de edad. Se reporta también con vuln_c y con ambos.

## Secundarios
- Período completo 1997–2026.
- Umbral uniforme de 25 °C (centro del rango 24–27 donde la validación temporal mostró información adicional; se rotula como exploratorio, porque se eligió después de ver la temporal).

## Advertencias fijadas de antemano
- Solo 34 comunas: poco poder; un nulo no refuta el modelo.
- k_c y la vulnerabilidad se correlacionan: no se pueden separar del todo.
- La estructura de edad de los caminantes del modelo sale de la EOD por vulnerabilidad, no del censo por comuna.
- Muertes y exposición no son de las mismas personas: el 55% muere en casa.

Se reporta todo, salga como salga.

---
**Enmienda 1 (2026-10-01, antes de correr, por factibilidad de cómputo):** con 102 estratos, un spline de tiempo por estrato exige matrices de varios GB. Se reemplaza por: efecto fijo de estrato + tendencia lineal por estrato + spline común de tiempo (df=5) + spline de día de temporada (df=4) + día de semana. Todo lo demás queda igual.
