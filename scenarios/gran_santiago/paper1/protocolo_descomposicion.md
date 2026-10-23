# Protocolo: descomposición de la exposición (afirmación C1)

**Fijado el 2-oct-2026, ANTES de correr.**

## Pregunta
¿El patrón espacial de la carga de calor por adulto mayor se explica más por la actividad (quién camina y cuánto) o por la intensidad térmica mientras camina?

## Datos
- 15 días reales de olas de calor (5 eventos × 3 días) × 3 semillas.
- La carga se promedia por agente sobre días y semillas.
- Se repite con 5 campos espaciales de calor (`descomp_run.py`): F0, F1, F2, F3 y FLAT (sin variación espacial del peligro: misma temperatura y misma sombra en todas las rutas).

## Unidad
Zona censal (Censo 2024) con ≥ 50 adultos mayores. Como sensibilidad, comuna.

## Análisis 1: descomposición multiplicativa
La carga por adulto mayor de la zona *z* se separa en tres factores:

B_z = H_z / N_z = P_z × M_z × I_z

| Factor | Definición |
|---|---|
| P_z (participación) | caminantes / adultos mayores |
| M_z (duración) | minutos caminados por caminante |
| I_z (intensidad) | grados-minuto sobre el umbral por minuto caminado, en °C |

En logaritmos los factores se suman. La participación de cada factor en la variación entre zonas se mide como

s_k = cov(log factor_k, log B) / var(log B),

ponderado por N_z. Las tres participaciones suman 1. Se excluyen las zonas con B = 0 y se informa cuántas son.

**Advertencia de interpretación:** I_z mezcla el peligro espacial (temperatura y sombra en la ruta) con el horario de la caminata y el umbral por edad. Por eso hace falta el análisis 2.

## Análisis 2: contrafactual sin variación espacial del peligro
- Correlación (Pearson, ponderada por N_z) entre B_z con el campo F y B_z con FLAT.
- R² = proporción del patrón espacial de la carga que se reproduce **sin ninguna variación espacial del calor**.
- Se informa para F0 (principal) y para F1–F3.

## Lectura (fijada antes)
- **R²(F0 ~ FLAT) ≥ 0,8:** la actividad explica la mayor parte del patrón espacial. C1 se sostiene.
- **R² entre 0,5 y 0,8:** ambos componentes pesan. C1 se redacta como "comparable".
- **R² < 0,5:** el calor domina el patrón y C1 se reescribe.

Se reportan también los resultados con F1–F3, cualquiera sea el resultado.

## Resultado (2-oct-2026, agregado DESPUÉS de correr; ver descomp_resultados.txt)
- **R²(F0 ~ FLAT) = 0,73** en zonas (0,69 en comunas). Cae en la banda 0,5–0,8 → **C1 se redacta como "ambos pesan"**.
  - Heat Watch: 0,78.
  - Altitud ×3: 0,42.
  - Patrón LST: 0,50.
- **Participación en la varianza del log de la carga (zonas, F0):**
  - participación 47%;
  - duración 14%;
  - intensidad 39%.
  - Con FLAT la intensidad baja a 4%: es lo que aportan el horario y el umbral por edad. La diferencia (~35 puntos) es el aporte del calor espacial.
- **Comparación con el índice estático (no pre-especificada):** Spearman 0,38 entre carga simulada e índice estático. Solo el 22% de las zonas del quintil superior simulado está también en el quintil superior del índice; al azar sería 20%.
