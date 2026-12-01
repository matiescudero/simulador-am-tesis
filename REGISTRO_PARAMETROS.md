# Registro de procedencia de parámetros (modelo principal, `SimConfig.principal()`)

**Regla:** todo parámetro nuevo o modificado se anota aquí **el mismo día**, con su fuente y su estado. Si no hay fuente, se anota como SUPUESTO y se agenda una sensibilidad.

Estados:
- **VERIFICADO**: fuente leída y valor comprobado.
- **DERIVADO**: calculado por nosotros desde datos, con su script.
- **SUPUESTO**: sin fuente; requiere sensibilidad.
- **PENDIENTE**: hay cita, pero falta verificarla.

Creado el 8-oct-2026.

## Población y movilidad (capa invariante v7)
| Parámetro | Valor | Dónde | Fuente | Estado |
|---|---|---|---|---|
| Agentes por adulto mayor | 1 | `config.py` AGENTES_POR_AM | Censo 2024 (INE), manzana | DERIVADO |
| Índice de vulnerabilidad | media de z: % 60+, discapacidad, analfabetismo, hacinamiento, allegados, camina al trabajo; − % terciaria. Tercios | `notebooks/1.vulnerability_index_zona.ipynb` | Censo 2024 | DERIVADO (pesos arbitrarios, iguales) |
| Logit de caminar | ln(dist. al 10º comercio), auto, vuln, edad | `data/processed/eod/tabla_walk_access_logit.csv` | EOD 2012, 60+, ponderado | DERIVADO |
| Propósitos, distancias objetivo, horas de salida | tablas EOD | `eod_tables.py`, `sim_config.dep_hour_weights` | EOD 2012 | DERIVADO |
| Ruta | camino más corto en la red OSM | `invariant/routes.py` | — | SUPUESTO (limitación declarada) |
| Largo máximo de ruta | 4.500 m | `config.py` UMBRAL_CAMINATA_M | ~1,5 × 3 km en línea recta | SUPUESTO |
| **Permanencia en destino** | salud U(45,90), comercio U(25,50), recreación U(15,40) min | `sim_config.dwell_by_purpose` | **sin fuente** (commit 8e990e9) | **SUPUESTO**; sensibilidad ×0,5 / ×1,5 hecha el 8-oct: carga ±0,4%, brecha sin cambio → robusto |
| Velocidades por edad | 77,4 / 71,7 / 57,3 m/min | `WALK_SPEED_BOHANNON` | Bohannon & Andrews 2011, promedio H/M | VERIFICADO |

## Térmico
| Parámetro | Valor | Dónde | Fuente | Estado |
|---|---|---|---|---|
| Forzamiento | ERA5-Land (T, HR) + ERA5 (viento, Rs), celda −33,40/−70,60 | `data/raw/era5/` | Open-Meteo era5_seamless | VERIFICADO |
| Corrección de sesgo | hora × 6 tipos de día, de −2,4 a +2,2 °C | `TEMP_BIAS_ERA5S` | 9 estaciones SINCA 2003–2025 (`banco_v7/benchmark_unified/bias_table.py`) | DERIVADO |
| Gradiente de altitud | −6,5 °C/km, 12–20 h | `uhi_beta_by_hour` | tasa estándar; evaluada con SINCA y Heat Watch (−5,0 [−5,8; −4,1]) | VERIFICADO |
| Altitud de ruta | media de SRTM (suavizado 150 m) en origen, punto medio y destino de la línea recta O→D | `walkers.parquet` elev_route (`banco_v7/benchmark_unified/build_v7_elev.py`) | SRTM vía GEE | DERIVADO (aproximación: no es el promedio a lo largo de la ruta) |
| Altitud de referencia | 583 m | `UHI_Z_REF_M` | media de las estaciones SINCA | DERIVADO |
| WBGT | Liljegren 2008, urbano, viento a 10 m | `met_profile.wbgt_liljegren` | Liljegren et al. 2008; pywbgt (Kong & Huber 2022) | VERIFICADO |
| Presión | 949,9 hPa | `surface_pressure_hpa` | ERA5, días calurosos | DERIVADO |
| Copa que da sombra | altura ≥ 3 m, ventana de 9 m | `invariant/canopy.py` | Meta/WRI (Tolan et al. 2024) | SUPUESTO (umbral de 3 m) |
| **Transmitancia bajo copa** | 0,15 | `shade_transmittance` | **sin fuente** (commit 96e6fae) | **SUPUESTO**; sensibilidad 0,05 / 0,30 hecha el 8-oct: carga ±2%, brecha 1,36–1,48, % evitado a 400 km 6,7–11,1%, ranking igual → robusto en conclusiones, no en magnitudes |
| Enfriamiento del aire por árboles | no se modela (−0,56 °C por 100% de copa) | — | Heat Watch, P2 | DERIVADO |

## Umbral y métrica
| Parámetro | Valor | Dónde | Fuente | Estado |
|---|---|---|---|---|
| RAL NIOSH | 59,9 − 14,1·log10 M | `heat_load.build_agents` | NIOSH 2016, cap. 8 | VERIFICADO |
| Metabolismo en reposo | 2,6 mL O2/kg/min | `niosh_rest_w_per_kg` | Hall et al. 2013 | VERIFICADO (cita: autores PENDIENTE) |
| Costo neto de caminar | 2,64 J/kg/m | `niosh_walk_cost_j_kg_m` | Das Gupta et al. 2021 | VERIFICADO (título PENDIENTE) |
| Masa corporal | 70 kg | `niosh_body_mass_kg` | convención | SUPUESTO |
| Reducción por edad | 3,0 °C | `older_adult_decrement` | Wolf et al. 2023; Kenney et al. 2025 (2,5–3,5 °C) | VERIFICADO (Kenney: autores PENDIENTE) |

## Cómo usar este registro
- El paper y la tesis citan desde aquí. La columna "Estado" define si un valor puede presentarse como respaldado o debe presentarse como supuesto.
- Al cambiar un valor: actualizar la fila, poner la fecha y anotar qué resultados hay que recorrer.

### 2026-10-22 — Tipos de sombra en el tiempo (`scenarios/gran_santiago/revision_ceus/rev_sombra_tipos.py`, exploratorio para reunión)
| Parámetro | Valor | Fuente / estatus |
|---|---|---|
| Fracción de sombra de toldos/velas en los tramos intervenidos | 0,8 | SUPUESTO (cubren la vereda pero no cada metro del tramo); sin fuente |
| Transmitancia bajo toldo | 0,15 (igual que la copa) | SUPUESTO heredado de la copa |
| Crecimiento de la copa de árboles nuevos | logística, mitad de la copa a los 6 / 10 / 15 años | SUPUESTO; la literatura solo indica 15–30 años hasta sombra importante (simulación de Zúrich, Univ. de Cambridge, repositorio 1810/362191) |
| Km de toldos | 25, 50, 100 en los tramos de mayor flujo | Diseño del escenario |

### 2026-10-23 — Presupuestos de arbolado en número de árboles (paper 1, §6; `revision_ceus/rev_presupuesto_chico.py`)
| Parámetro | Valor | Fuente / estatus |
|---|---|---|
| Densidad de arbolado de calle para convertir km en árboles | ~1 árbol cada 10 m de calle (100 por km) | Barcelona, AdapteCCa (caso práctico); SUPUESTO para Santiago, solo para dar escala, no entra a la simulación |
| Presupuesto chico | 20 km (~2.000 árboles) | Diseño: escala de un corredor o comuna (cf. eje de 20 km del programa Arbolado Urbano del GORE RM, 2024) |
| Referencia de escala de programa real | 30.000 árboles en la 1ª etapa; meta de 200.000 | GORE RM, programa Arbolado Urbano (prensa 2024; VERIFICAR documento oficial) |

### 2026-11-10 — Sensibilidades pedidas por la profesora guía (paper 1; `revision_ceus/rev_ronda3.py`, `protocolo_ronda3.md`)
| Parámetro | Valor | Fuente / estatus |
|---|---|---|
| Meta de copa al plantar | 50% del largo del tramo | SUPUESTO, sin fuente (solo 2,7% de la red tiene hoy esa cobertura). Sensibilidad con 30% y 70%: flujo evita 5,5% / 13,0% (9,3% con 50%); flujo / mejor rival 3,9× / 4,0× → robusto en la comparación, no en la magnitud |
| Forma horaria del gradiente por altitud | escalón 12–20 h | SUPUESTO de forma. Sensibilidad con rampa lineal de 2 h en cada extremo (0,5 × γ a las 11 y 21 h): carga comunal −2,8% a +0,7%, total +0,01%, % evitado sin cambio → robusto |
| Índice de vulnerabilidad sin % 60+ ni % camina al trabajo | 5 componentes en vez de 7 | Prueba de sensibilidad: 19% de las manzanas cambia de tercil (Spearman 0,94); reglas y medidas que usan el índice casi sin cambio. NO se regeneró la capa de movilidad |
| Días calurosos (calibración SINCA) | T máx. ERA5 ≥ 30 °C | Definición usada en `calibracion_temperatura_sinca.txt`; ahora explícita en el paper (§5.1) |
