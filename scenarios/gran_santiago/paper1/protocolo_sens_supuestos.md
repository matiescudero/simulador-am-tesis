# Protocolo: sensibilidad a dos parámetros sin fuente documentada

**Fijado el 8-oct-2026, ANTES de correr.**

## Motivo
Hay dos parámetros del modelo principal sin fuente registrada:
- **Transmitancia de radiación bajo la copa = 0,15.** Entró en el commit 96e6fae (25-sep-2026) sin cita.
- **Tiempos de permanencia en destino.** Salud U(45,90), comercio U(25,50) y recreación U(15,40) min. Vienen del commit 8e990e9, de la etapa temprana, sin fuente.

Mientras no se encuentre una fuente, se declaran como supuestos y se prueba si cambian los resultados.

## Variantes
| Código | Cambio |
|---|---|
| T05 | transmitancia 0,05 |
| T30 | transmitancia 0,30 |
| D05 | permanencias × 0,5 |
| D15 | permanencias × 1,5 |

## Corridas
- **A:** base en los 15 días de olas de calor × 3 semillas, con las cuatro variantes.
- **B:** arborización a 400 km en los 9 días de prueba × 3 semillas, solo con T05 y T30. Estrategias: base, simulador, flujo, estático, vulnerabilidad y aleatorio_1.

## Métricas
- Carga por adulto mayor.
- Brecha entre comunas (5 más vs 5 menos vulnerables).
- % de carga evitada por estrategia.

## Criterios de "conclusión robusta" (fijados antes)
1. **Brecha:** la base queda dentro del rango ya reportado por los campos de calor (1,31–1,87).
2. **Arborización:** con T05 y T30 se mantiene el orden. Simulador ≈ flujo (razón 0,9–1,1) y ambos ≥ 3 × el mejor de estático, vulnerabilidad y aleatorio.
3. **Nivel:** el cambio en la carga media se reporta. Se espera que la transmitancia cambie el nivel; eso no invalida las comparaciones relativas.

Si algún criterio falla, se reporta en el paper como una dependencia del supuesto.

## Resultado (8-oct-2026, agregado DESPUÉS de correr; ver sens_supuestos_resultados.txt)
- **Criterio 1 (brecha): SÍ en las 4 variantes.**
  - Transmitancia 0,05 → 1,48; 0,30 → 1,36.
  - Permanencias ×0,5 y ×1,5 → 1,43 (sin cambio).
- **Criterio 2 (arborización): SÍ.**
  - Simulador/flujo = 0,997 y 0,996.
  - Flujo/mejor rival = 5,45 y 5,43 (principal 5,44).
- **Nivel:**
  - la transmitancia cambia la carga base en ±2%;
  - el % evitado a 400 km va de 6,7% (0,30) a 11,1% (0,05);
  - las permanencias no cambian nada (< 0,5%).
- **Conclusión:** ambos supuestos afectan magnitudes, no conclusiones. Se declaran como supuestos con esta sensibilidad en el suplementario.
