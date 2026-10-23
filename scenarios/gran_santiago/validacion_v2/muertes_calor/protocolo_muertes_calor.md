# Protocolo: muertes atribuibles al calor por comuna y conversación con el simulador
Fijado el 22-oct-2026, **antes** de cruzar cualquier resultado con el simulador.

**Contexto:** los análisis espaciales preregistrados (validación espacial v2, urgencias v2, heterogeneidad) no encontraron una modificación espacial del efecto del calor que se pudiera atribuir al simulador. Este análisis es **posterior y exploratorio**. Su origen es un análisis descriptivo del DEIS (`mapas_exceso/atlas_calor.py`, 22-oct), que mostró que el efecto relativo del calor es parecido entre comunas, pero que las muertes por calor se concentran donde la mortalidad de base es mayor. Se reporta todo, salga como salga.

## Datos (sin simulador)
- **Muertes:** defunciones DEIS por causas naturales (CIE-10; sin S–Y ni U07/U09/U10) de residentes de 60+ de las 34 comunas.
  - Período: veranos (nov–mar) 1997–2026, sin 2020–2022 (COVID), es decir, 28 veranos.
- **Población:** microdato de personas del Censo 2024, por comuna y grupo de edad (60–74, 75–84, 85+).
- **Calor:** T3 = promedio de la temperatura máxima diaria del día y de los dos anteriores (ERA5-Land, celda del centro).
  - Término de calor: h = max(0, T3 − T0), con **T0 = 25,5 °C**, elegido a nivel de ciudad por la mejor devianza entre 24 y 30 °C. Queda fijo.

## Estimación
1. **Efecto relativo:** para cada comuna × grupo de edad, GLM cuasi-Poisson de las muertes diarias.
   - Covariables: efectos fijos de verano y de mes, día de la semana, feriados y β·h.
   - Se usan los 28 veranos.
2. **Suavizado empírico bayesiano:** dentro de cada grupo de edad, β se encoge hacia la media de la ciudad según su precisión (τ² de DerSimonian–Laird).
3. **Muertes atribuibles:** Σ muertes × (1 − exp(−β·h)), calculada **solo en los veranos recientes 2015–2026** (sin 2020–22, es decir, 9 veranos), para que el denominador (Censo 2024) corresponda.
   - Esto corrige el sesgo del análisis descriptivo: este dividía 28 veranos por la población de 2024, lo que subestima a las comunas que crecieron.
4. **Indicador principal:** tasa de muertes atribuibles al calor por 1.000 adultos mayores de 60+ por verano.
   - Ajuste directo por edad (pesos = población de 60+ de la ciudad por grupo).
   - Versión suavizada (principal) y bruta.
   - IC 95% por el método delta a partir del error estándar de β.
5. **Descomposición:** mortalidad de base de verano ajustada por edad (2015–2026) × efecto relativo = tasa de muertes por calor.

## Conversación con el simulador (pruebas fijadas)
- **Exposición simulada por comuna (k_c):** carga de calor al caminar por adulto mayor (`validacion_v2/mes_*.parquet`, modelo principal; promedio de 3 días como en la validación v2), dividida por la de la ciudad.
  - Se promedia en los días calurosos definidos **por temperatura**: el 10% más alto de T3 en los veranos 2011–2026 sin 2020–22.
- **Prueba A:** Spearman entre k_c y la tasa de muertes por calor (suavizada, ajustada por edad).
  - Se espera positiva, pero puede reflejar la vulnerabilidad común y no la caminata.
- **Prueba B (la exigente):** Spearman parcial entre k_c y la tasa de muertes por calor, controlando la mortalidad de base ajustada por edad.
  - Se hace con rangos: residuos de regresiones de rangos.
  - Con 34 comunas, la significación se reporta con un test de permutación (10.000).
- **Prueba C (capa térmica):** se reemplaza la temperatura de la ciudad por la temperatura de cada comuna según la capa térmica del modelo:
  - T3_c = T3 − 6,5 °C/km × (z_c − 583 m);
  - z_c = altitud media de las manzanas, ponderada por adultos mayores (SRTM suavizado 150 m, el mismo DEM del modelo);
  - variante secundaria: z_c = altitud media de las rutas simuladas de los caminantes de la comuna (`elev_route`).
  - Se suma la devianza de los 102 GLM comuna × edad con h_c frente a h. **Criterio:** la capa térmica "aporta" si la devianza total baja **y** baja en más de la mitad de las comunas. Se reporta también cuántas.
- **Resultado:** A, B y C se reportan siempre, y ningún resultado cambia el mapa principal.

## Sensibilidades (se reportan, no se eligen)
- Desenlaces: muertes en la casa y 85+.
- 6 sectores en vez de 34 comunas.
- Efecto relativo estimado solo con 2011–2026.

## Limitaciones fijadas de antemano
- Una sola temperatura para la ciudad en el mapa principal.
- Muertes por comuna de residencia, no por lugar de exposición.
- 34 unidades: poco poder para las pruebas A–C.
- El ajuste por edad usa la población de 2024.
- La causa en el certificado no identifica el calor.
