# Protocolo validación espacial (fijado 2026-09-25, ANTES de ver resultados)

**Pregunta:** ¿la distribución espacial de la exposición que genera el simulador explica *dónde* aumenta la mortalidad de 60+ los días calurosos?

## Datos
- Los mismos filtros y días que la validación temporal (muestra principal: T_max ∈ [26, 38]).
- Muertes diarias por comuna de residencia (34 comunas).
- Exposición comunal diaria, calculada con el emulador:
  - índice_c,t = carga por adulto mayor de la comuna (Σ caminantes × calor / adultos mayores 60+ del censo 2024);
  - índice_ciudad,t = el mismo cálculo para toda el área;
  - todos con rezagos 0–2.
- Vulnerabilidad comunal: % de adultos mayores en manzanas de vulnerabilidad alta (censo 2024).

## Test A: modelo conjunto, comuna × día (principal)
- GLM cuasi-Poisson.
- Confusores:
  - efecto fijo de comuna × spline de tiempo (df=10), para absorber cambios de población y tendencia de cada comuna;
  - spline de día de temporada (df=4) + día de semana.
- Modelos:
  - A1: + índice_ciudad (misma exposición para todas las comunas).
  - A2: + índice_c (exposición espacial del simulador). Mismo número de parámetros que A1.
  - A3: + índice_ciudad + índice_ciudad × vuln_c (competidor: la vulnerabilidad modifica el efecto).
  - A4: + índice_ciudad + índice_ciudad × vuln_c + índice_ciudad × k_c, donde k_c = índice_c / índice_ciudad medio en días calurosos.
- Criterios:
  - **La distribución espacial aporta** si la desviación de A2 < A1. Son modelos del mismo tamaño, así que se comparan directo. Además se reporta la desviación fuera de muestra dejando un verano fuera (LOSO-CV).
  - **Aporta más allá de la vulnerabilidad** si en A4 la interacción con k_c es significativa (prueba F, p < 0,05) con el término de vulnerabilidad incluido.

## Test B: meta-regresión (descriptivo, complementa A)
- Por comuna: RR por 10 unidades de índice_ciudad, con los confusores de la validación temporal.
- Regresión ponderada (1/se²) de log RR_c sobre k_c, sobre vuln_c y sobre ambos. Se reportan pendientes, IC y R².

## Advertencias fijadas de antemano
- 34 comunas: poco poder estadístico. Un resultado nulo no refuta el modelo.
- k_c y la vulnerabilidad se correlacionan ~0,7, así que no se pueden separar del todo.
- Los adultos mayores y los caminantes corresponden a 2024; la mortalidad es de 1997–2026.

Se reporta todo, salga como salga.
