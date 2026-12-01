# Protocolo ronda 3 — sensibilidades pedidas por la profesora guía (fijado 2026-11-10, ANTES de correr)

Origen: observaciones a la versión del paper revisada en Overleaf (correo de noviembre 2026). Son análisis de
sensibilidad posteriores a los protocolos originales; no se suman a las 12 condiciones de robustez pre-especificadas
y se reportan aparte como tales. Todo a 400 km, movilidad principal (M0), días de prueba (9) × 3 semillas.

## A. Rampa del gradiente por altitud (Ec. 1)
- Principal: γ(h) = −6,5 °C/km para 12 ≤ h ≤ 20 y 0 en el resto (escalón).
- Alternativa `ramp`: rampa lineal de dos horas en cada extremo. γ sube de 0 a las 10 h a −6,5 a las 12 h y baja de
  −6,5 a las 20 h a 0 a las 22 h. El modelo aplica γ por hora, así que queda 0,5 × γ en las horas 11 y 21.
- La regla de exposición completa se vuelve a derivar con los días de entrenamiento bajo `ramp`.
- Se evalúan: base, flujo, exposición completa (re-derivada) y las reglas de referencia
  (estatico, vulnerabilidad, sin_arboles, aleatorio_1, SR_pop_250, SR_heat_250).
- Se reporta: carga base, % evitado por regla, exposición completa como % de flujo, flujo / mejor rival.

## B. Meta de copa (50% en el principal)
- Alternativas: 30% y 70%. Cambia el déficit de copa de cada tramo (max(0, meta − copa)), con eso los tramos
  candidatos, el ranking de todas las reglas y la sombra que agrega cada tramo plantado.
- Reglas: flujo, exposición completa, SR_pop_250, estatico, vulnerabilidad, sin_arboles, aleatorio_1.
- Se reporta lo mismo que en A. Además, descriptivo: qué fracción de la red ya tiene copa ≥ 30/50/70%.

## C. Índice de vulnerabilidad sin "60+" ni "camina al trabajo"
- Índice alternativo: media de los z de discapacidad, analfabetismo, hacinamiento, allegamiento y −educación terciaria
  (se quitan pct_60mas y pct_camina). Terciles con el mismo procedimiento (qcut sobre las mismas manzanas).
- Alcance acotado: la capa de movilidad NO se regenera (el comportamiento sigue estratificado con los terciles
  originales). Se rehacen solo las reglas que usan el índice y las medidas de resultado que usan los terciles:
  estatico (z(1−NDVI) + z(%60+) + z(índice alt.)), vulnerabilidad, SR_vuln_250, SR_heat_250, hyb_l3.
- Se reporta: % de manzanas (y de personas 60+) que cambian de tercil, correlación de rangos entre índices,
  % evitado por regla, flujo / mejor rival, razón de disparidad municipal recalculada con los terciles alternativos
  y % de caminantes de manzanas de alta vulnerabilidad (alt.) que ganan sombra.
- Limitación declarada: no evalúa el efecto de los terciles sobre quién camina (logit de participación).

## Control
Antes de correr, el código de ranking re-implementado debe reproducir exactamente las selecciones de 400 km ya
evaluadas (meta 50%, índice original) para todas las reglas usadas.

## Criterio de lectura (fijado)
La conclusión del paper se considera robusta a cada alternativa si (i) la regla de flujo evita al menos el doble que
la mejor regla estática, residencial o aleatoria, y (ii) la regla de exposición completa queda entre 95% y 105% de la
de flujo. Se reporta el resultado cualquiera sea.
