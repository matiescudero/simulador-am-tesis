# Protocolo urgencias v2 (fijado 2026-10-01, ANTES de mirar los datos de urgencias 2010–2026)

**Por qué:** la mortalidad no distingue entre comunas. Las atenciones de urgencia de atención primaria (SAPU/SAR/SUR) son ~20 veces más frecuentes y corresponden a gente que se mueve. La v1 (6 veranos, índice del emulador) no mostró señal ni con la temperatura; ahora hay más del doble de veranos y el índice del simulador directo.

## Datos
- DEIS Atenciones de Urgencia 2010–2026 (archivos oficiales). SAPU, SAR y SUR de las 34 comunas simuladas. Comuna = comuna del establecimiento (aproximación a la de residencia).
- Columna 65 años y más.
- Causas: total (IdCausa 1, principal), circulatorio total (12), respiratorio total (2), traumatismos total (18). Si la glosa de un código cambia entre años, se usa la glosa equivalente.
- Período: noviembre a marzo, temporadas 2011–2026, sin 2020–2022 (igual que la validación v2).
- Días faltantes: se excluye el día-comuna si la atención total de 65+ es < 30% de la mediana de esa comuna en esa temporada.
- Exposición: la de validacion_v2 (simulador directo, modelo principal), índice de ciudad y comunal, rezagos 0–2.

## Test T (temporal, serie de la ciudad, requisito previo)
- Cuasi-Poisson. Confusores: efecto fijo de temporada + spline de día de temporada (df=4) + día de semana + feriados (8 dic, 24, 25 y 31 dic, 1 ene, Viernes y Sábado Santo).
- Modelos: M1 spline T_max df=3; M2 índice; M3 M1 + índice; M4 spline WBGT máx df=3. LOSO por temporada (nivel de la temporada excluida reajustado, igual en todos los modelos).
- **Criterios (desenlace principal: total 65+):**
  - C1: RR del índice > 1 con IC que excluye 1.
  - C2: mejora fuera de muestra de M2 ≥ la de M1.
  - C3: F de M3 vs M1 con p < 0,05.
- **Requisito:** si ni la temperatura (M1 vs M0, F) ni el índice muestran asociación positiva con el total, la parte espacial se reporta pero se declara no interpretable.

## Test A (espacial, panel comuna × día, total 65+)
- Confusores: comuna × temporada + comuna × spline de día de temporada (df=4) + día de semana + feriados.
- A1: índice_ciudad. A2: índice_comunal (mismo número de parámetros). A3: A1 + índice_ciudad × vuln_z. A4: A3 + índice_ciudad × k_z.
- **Criterios:**
  1. A2 mejor que A1 en muestra Y fuera de muestra (LOSO por temporada, nivel comuna-temporada reajustado).
  2. k_z > 0 con p < 0,05 en A4.

## Secundarios (exploratorios, corrección BH-FDR 10% entre ellos)
- Circulatorio, respiratorio, traumatismos: C3 temporal, criterio 1 espacial (A2 − A1 fuera de muestra) y k_z en A4.

## Advertencias fijadas
- La comuna del SAPU no es la de residencia.
- Quien tiene ISAPRE no aparece.
- 2014 tiene "datos preliminares".
- La demanda de urgencia es conductual: en el calor extremo, la gente puede evitar salir.
- La edad es 65+, no 60+.

Se reporta todo, salga como salga.

---
**Enmienda 1 (2026-10-01, antes de ver resultados):**
- Los establecimientos sin código reconocible en 2010–2022 (cobertura de comuna 80–87%) se asignan por coincidencia de nombre (≥ 0,85, revisada a mano) contra el registro MINSAL y los archivos 2023–2026 (urg_mapeo_por_nombre.csv).
- Quedan sin asignar y fuera: SAPU Dr. Yazigi y SAPU Dr. Albertz.
