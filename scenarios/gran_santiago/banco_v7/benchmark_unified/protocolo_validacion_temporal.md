# Protocolo validación temporal (fijado 2026-09-25, ANTES de ver resultados)

**Pregunta:** ¿el índice de exposición del simulador (vía emulador) se asocia con la mortalidad diaria de 60+ y predice al menos tan bien como la temperatura?

## Datos
- Defunciones DEIS 1997–2026. Periodo CIE-10 (1990–1996 usan CIE-9).
- Filtros:
  - edad ≥ 60;
  - residencia en las 34 comunas del área simulada;
  - causas naturales: se excluyen DIAG1 S*, T*, V*, W*, X*, Y* y U07/U09/U10 (COVID).
- Meses: noviembre a marzo. Se excluyen los veranos 2020–2022 (COVID).
- Clima: ERA5 horario (Open-Meteo) en el punto del sitio (−33,45; −70,65). Por día local:
  - T_max = máximo de temperatura_2m;
  - HR_min = mínimo de humedad relativa;
  - Rs_max = máximo de radiación de onda corta.

## Índice
- Emulador GP (PCA K=12) entrenado en banco_v7 (40 escenarios).
- Predice el mapa de calor por manzana; índice = calor medio por caminante, ponderado por n_agents.
- Muestra principal: solo días dentro del dominio, T_max ∈ [26, 38]. HR y Rs se recortan a la caja de entrenamiento; se reporta qué % se recortó.
- Exposición: promedio de rezagos 0–2 (el mismo para todas las variables).

## Modelos
- GLM cuasi-Poisson. Confusores comunes: spline de tiempo (df=10) + spline de día de temporada (df=4) + día de semana.
- M0: solo confusores.
- M1: + spline natural de T_max, df=3 (comparador principal, flexible).
- M1L: + T_max lineal.
- M2: + índice lineal.
- M3: + spline de T_max + índice.
- M4: + spline de WBGT máx. al sol (Liljegren), df=3. Comparador secundario: ¿el ABM agrega algo sobre el WBGT solo?

## Métricas y criterios
1. RR por rango intercuartil (IQR) del índice en M2, con IC 95%.
   - **Asociación validada** si el IC excluye 1 y RR > 1.
2. Desviación Poisson fuera de muestra, dejando un verano fuera (LOSO-CV), como mejora sobre M0.
   - **Predice al menos igual que la temperatura** si mejora(M2) ≥ mejora(M1).
3. Prueba F de M3 vs M1: ¿el índice agrega información sobre T_max?
4. Secundario: RR por IQR en 60–74, 75–84 y 85+. Consistente con el modelo si crece con la edad.
5. Sensibilidad (no cambia el criterio): todos los días de verano, con los inputs recortados a la caja.

Se reporta todo, salga como salga.
