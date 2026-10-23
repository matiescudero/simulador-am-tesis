# Protocolo: análisis de la revisión CEUS (P0.1–P0.3, P1)

**Fijado el 8-oct-2026, ANTES de correr cualquiera de estos análisis.** Especificación general: `TESIS/DATOS/CEUS_revision_brief_for_Claude_Code.md`. Todo lo de aquí es **sensibilidad o robustez**, no pre-registro original; así se rotula en el paper. Se reporta todo, salga como salga.

## Comunes
- **Arborización:** copa llevada a 50% en tramos bajo 50%; presupuestos de 100, 200 y 400 km.
- **Días:** entrenamiento ene-2019 y dic-2022; prueba feb-2023, ene/feb-2024 y feb-2025 (3 días × 3 semillas).
- **Métricas por regla:**
  - % de carga evitada;
  - % de caminantes con más sombra;
  - % de caminantes de vulnerabilidad alta con más sombra;
  - brecha entre comunas (5 más / 5 menos vulnerables);
  - Jaccard de las calles elegidas contra la regla de flujo.

## P0.2: reglas estáticas a escala de calle (comparador justo)
Para cada tramo candidato (punto medio), con los residentes 60+ de las manzanas cuyo punto representativo está a ≤ r metros (r = 100 y 250 m, ambos reportados, sin elegir después):

| Regla | Puntaje |
|---|---|
| SR_pop_r | pop_r × déficit |
| SR_vuln_r | pop_r × v_r × déficit (v_r = percentil medio del índice de vulnerabilidad, ponderado por mayores) |
| SR_heat_r | pop_r × v_r × h × déficit (h = percentil de la LST Landsat en el tramo; la capa de peligro típica de los mapas estáticos) |

**Criterio:** la afirmación "la movilidad le gana a la focalización estática" se mantiene si, a 400 km, flujo evita ≥ 2 × el mejor SR. Si no, se reescribe: "parte de la ganancia viene de igualar la escala del dato a la de la intervención".

## P1: regla híbrida eficiencia–distribución
Puntaje = déficit × Σ caminantes que usan el tramo × (1 + λ·1[manzana de origen de vulnerabilidad alta]), con λ ∈ {0 (= flujo), 1, 3, 10}. Grilla fija; no se elige λ después. Se reporta la frontera de % evitado vs brecha y vs % de caminantes vulnerables beneficiados.

## P0.3: robustez del ranking a la métrica de exposición
Métricas:
- NIOSH − 1,5;
- NIOSH sin reducción;
- umbral uniforme de 24 °C;
- umbral uniforme de 26 °C.

Para cada métrica, la regla "simulador" se re-selecciona con entrenamiento bajo esa métrica. Se evalúa a 400 km: base, simulador_m, flujo, estático, vulnerabilidad, sin árboles, aleatorio_1, SR_pop_250 y SR_heat_250.

**Criterio:** el orden "simulador ≈ flujo ≫ reglas estáticas" se mantiene en todas las métricas.

## P0.1: robustez a la movilidad
- **C. Respuesta conductual al calor.** En los días de prueba se eliminan al azar viajes discrecionales:
  - variante B1: recreación −8% y compras −4%, magnitudes de Renninger & Cabrera 2026;
  - variante B2: el doble de B1.

  Las selecciones no cambian (el planificador usa el flujo de un día normal).
- **B. Rutas.** Mroute: camino más corto con costo de arista = largo × exp(N(0, 0,3)).
- **A. Destinos.** Mdest: destino al azar entre los 5 candidatos más cercanos a la distancia objetivo.
- **Para Mroute y Mdest:**
  - flujo y simulador se recalculan con esa movilidad;
  - las reglas estáticas son las mismas, pero se evalúan con las rutas de esa movilidad;
  - "flujo_M0" (calles elegidas con la movilidad principal, evaluadas en el mundo alternativo) mide el costo de equivocarse de modelo de movilidad.
- **Se reporta:**
  - Spearman del flujo por tramo contra el principal;
  - Jaccard de las selecciones;
  - % evitado por regla.

**Criterio:** la conclusión se mantiene si, en cada movilidad alternativa, flujo_M y flujo_M0 evitan ≥ 2 × el mejor de las reglas estáticas y SR. Si no, se reporta qué precisión de movilidad se necesita.

## Restricciones
- No se elige ningún parámetro (r, λ, σ, k, umbral) mirando resultados.
- La descomposición del "~3/4" se reescribe como "quitar la variación espacial del calor conserva el 73% de la variación entre zonas" (sin atribución causal).

## Resultados (8-oct-2026, agregados DESPUÉS de correr; ver rev_resumen.txt, rev_resultados.csv, rev_movilidad_diag.csv)
- **P0.2:** criterio SÍ.
  - A 400 km: flujo 9,29%; mejor regla residencial por calle (SR_pop_250) 2,35%; índice por zona 1,71% → razón 3,95.
  - Bajar la regla estática a escala de calle la mejora (1,71 → 2,35%) pero no cierra la brecha.
  - Jaccard de las SR con flujo ≤ 0,05.
- **P1:** la híbrida λ=3 evita 8,35% con disparidad 1,20 y beneficia al 70% de los caminantes de vulnerabilidad alta. La estática por zona: 1,71%, disparidad 1,30, 14%. La estática queda dominada en ambos objetivos.
- **P0.3:** criterio SÍ en las 4 métricas.
  - Razón flujo/mejor rival entre 3,88 y 4,00.
  - El % evitado por flujo va de 9,3 a 30,5% según el umbral.
  - Simulador/flujo entre 0,99 y 1,02.
- **P0.1-C:** criterio SÍ. Con B1 y B2 no hay cambios materiales (flujo 9,33 / 9,36%).
- **P0.1-B (Mroute):** criterio SÍ.
  - Rutas +4%; Spearman del flujo por tramo 0,56; Jaccard de las selecciones 0,29–0,32.
  - Flujo re-derivado 9,55%; flujo_M0 6,98%; mejor rival 2,37%.
- **P0.1-A (Mdest):** criterio SÍ.
  - 95,7% cambia de destino, pero el flujo por tramo se mantiene (Spearman 0,96); Jaccard 0,66–0,70.
  - Flujo 9,41%; flujo_M0 9,08%; mejor rival 2,34%.
  - Nota: una primera versión de Mdest usó por error los destinos de otra zona (config.ZONA='suroriente'). Se detectó por las distancias (4,5 km), se borró y se rehízo con archivos explícitos de Gran Santiago antes de analizar.
- **Conclusión:** ningún análisis de robustez invierte el resultado central. La movilidad determina qué calles conviene sombrear; el detalle térmico cambia la magnitud de la disparidad, no la ubicación.
