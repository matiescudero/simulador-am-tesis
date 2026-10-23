# Protocolo: sensibilidad de la focalización de arbolado al campo espacial de calor

**Fijado el 2-oct-2026, ANTES de correr.** Se reporta todo, salga como salga.

## Pregunta
En el modelo principal, la temperatura del aire varía en la ciudad solo con la altitud (DE entre caminantes ≈ 0,5 °C). Con eso, la estrategia de arbolado que usa calor + movilidad ("simulador") elige casi las mismas calles que la que usa solo movilidad ("flujo"): 90–92% en común y el mismo % evitado.

¿Ese resultado es una propiedad de la ciudad o del campo de calor que le damos al modelo? ¿Con contrastes de calor más fuertes, o con otro patrón espacial, el calor cambia dónde conviene arborizar?

## Campos (anomalía espacial de la temperatura del aire por ruta, en °C)
Se aplican igual que el campo principal: de 12 a 20 h, mediante `uhi_x = ΔT / (−0,0065)`. Todos conservan el **nivel**: la media ponderada por caminantes es igual a la del campo de altitud. Así solo cambia el contraste espacial.

| Campo | Definición | Rol |
|---|---|---|
| F0 altitud | campo principal (`uhi_x` de v7) | referencia (resultados ya existentes) |
| F1 Heat Watch | promedio, ponderado por largo de tramo, del mapa de temperatura de la tarde de Heat Watch (20-ene-2024, 10 m) sobre la ruta, centrado. Rutas con < 50% del largo cubierto por el mapa → se mantiene la altitud. | **empírico**: incluye contrastes por cobertura del suelo, no solo altitud |
| F2 altitud ×3 | 3 × (anomalía de altitud − media) + media | **estrés**: contrastes 3 veces mayores que los observados |
| F3 patrón LST | z-score de la LST Landsat promedio de la ruta × DE de F2 + media | **estrés con el patrón de los mapas de "zonas calientes"**: si el aire siguiera a la superficie |

## Diseño (idéntico al escenario de arbolado principal)
Para cada campo F:
1. **Entrenamiento:** mismos días (ene-2019, dic-2022; 3 días × 3 semillas). Se calcula la carga por agente con F.
2. **Selección:** estrategia nueva `simulador_F`, con el mismo puntaje que la del simulador (exposición por metro × déficit de copa), pero calculado con F. Las demás estrategias no dependen del calor y **no se re-seleccionan**:
   - aleatorio 1–3;
   - estático;
   - vulnerabilidad;
   - sin árboles;
   - flujo;
   - simulador original (entrenado con F0).
3. **Evaluación:** días de prueba (feb-2023, ene/feb-2024, feb-2025; 3 días × 3 semillas), con **todas** las estrategias simuladas bajo F, más la base bajo F. Presupuestos: 100, 200 y 400 km.

## Criterios (decididos de antemano)
Métricas: % de carga evitada en los días de prueba y coincidencia de calles entre `simulador_F` y flujo.

- **H1. ¿El patrón de calor cambia la focalización bajo F?**
  - Condición: a 400 km, la coincidencia simulador_F–flujo es < 80% **y** el % evitado de simulador_F es ≥ 1,10 × el de flujo.
- **H2. ¿Se mantiene C2 (la movilidad le gana a los índices estáticos) bajo F?**
  - Condición: a 400 km, el % evitado de flujo es mayor que el de estático, el de vulnerabilidad y el máximo de los 3 sorteos al azar.

## Interpretación (fijada antes)
- **H1 NO en F1:** con contrastes de calor observados (Heat Watch), la movilidad determina la focalización. C1 se sostiene tal como está redactada.
- **H1 SÍ solo en F2/F3:** el calor espacial cambiaría la focalización si los contrastes fueran ≥ 3 veces los observados. Se reporta como la condición bajo la cual la conclusión cambia.
- **H1 SÍ en F1:** C1 debe reescribirse. El campo de altitud subestima la heterogeneidad que importa para focalizar, y eso pasa a ser un resultado y una limitación del modelo principal.
- **H2 NO en algún campo:** C2 se restringe a los campos donde se cumple.

## Notas
- Heat Watch no tiene licencia de redistribución. Solo se publican agregados (ΔT por ruta), no el raster.
- La LST es de un día de verano de Landsat (≈ 10:30). Se usa solo su patrón espacial (z-score), no su magnitud.

## Resultado (2-oct-2026, agregado DESPUÉS de correr; ver resultados_campos.txt)
- **H1: NO en ningún campo.** Coincidencia simulador_F–flujo a 400 km: Heat Watch 92%, altitud×3 84%, LST 86%. Razón de % evitado simulador_F / flujo: 0,996 / 0,984 / 0,986. Con contrastes de estrés, la estrategia con calor rinde incluso levemente **menos** que la de flujo.
- **H2: SÍ en todos.** Flujo evita 9,2–9,3% vs ≤ 1,71% del mejor rival (estático, vulnerabilidad o azar).
- **Hallazgo no previsto, que se reporta:** la **brecha** entre comunas vulnerables y no vulnerables depende fuertemente del campo:
  - altitud 1,43;
  - Heat Watch 1,31;
  - altitud×3 1,68;
  - LST 1,87.

  El patrón espacial del calor no cambia *dónde* conviene arborizar, pero sí *cuánta desigualdad* se mide. La cifra de brecha de C3 debe presentarse con este rango.
