"""
SimConfig — parámetros conductuales del ABM.

Movido verbatim de src/simulation.py. Son los parámetros FIJOS en el banco
operacional (velocidad de caminata, umbrales WBGT, cooling NDVI aditivo). Lo
que varía entre escenarios del banco es la meteorología, que NO vive acá sino
que entra como argumento a make_wbgt_profile (T_max, HR_min, Rs_max).

Formulación WBGT aditiva de la tesis: ndvi_alpha=2.5 (reducción aditiva, no
multiplicativa), sin cooling_strength (ese era del paper WSC previo).
"""
from __future__ import annotations
from dataclasses import dataclass, field


# Corrección de la temperatura de la ciudad: diferencia media (°C) estaciones SINCA − ERA5-Seamless
# (Open-Meteo 'era5_seamless': T/HR de ERA5-Land 0,1°, celda −33,40/−70,60) por hora local oficial
# (America/Santiago) y tipo de día según la T_max diaria de ERA5-Seamless (filas: <24, 24–26, 26–28,
# 28–30, 30–32, ≥32 °C). Veranos nov–mar 2003–2025, 9 estaciones, descontando el desfase propio de cada
# estación por hora (la tabla corresponde al promedio de las 9, cuya altitud media es UHI_Z_REF_M).
# Scripts: bias_table.py / bias_compare.py / bias_balanced.py en banco_v7/benchmark_unified.
TEMP_BIAS_BINS = (24.0, 26.0, 28.0, 30.0, 32.0)
TEMP_BIAS_ERA5S = (
    (-0.38, -0.64, -0.88, -1.08, -1.15, -1.19, -1.19, -0.64, 0.15, 0.19, 0.06, 0.24, 0.52, 0.82, 1.19, 1.63, 1.99, 2.16, 2.03, 1.52, 0.81, 0.51, 0.29, 0.08),
    (-0.64, -0.96, -1.29, -1.64, -1.81, -1.91, -1.96, -1.25, -0.03, 0.27, 0.22, 0.46, 0.74, 1.06, 1.35, 1.70, 1.95, 2.00, 1.75, 1.19, 0.46, 0.14, -0.06, -0.25),
    (-0.60, -1.01, -1.46, -1.86, -2.07, -2.21, -2.30, -1.54, 0.25, 0.70, 0.64, 0.96, 1.22, 1.39, 1.60, 1.82, 2.04, 2.09, 1.83, 1.28, 0.51, 0.18, -0.03, -0.23),
    (-0.47, -0.92, -1.43, -1.86, -2.12, -2.25, -2.33, -1.51, 0.77, 1.26, 1.10, 1.37, 1.60, 1.73, 1.84, 1.98, 2.13, 2.11, 1.85, 1.37, 0.58, 0.23, 0.04, -0.17),
    (-0.43, -0.94, -1.47, -1.96, -2.26, -2.34, -2.39, -1.59, 1.19, 1.64, 1.32, 1.56, 1.75, 1.81, 1.90, 2.03, 2.11, 2.03, 1.73, 1.29, 0.49, 0.13, -0.04, -0.28),
    (-0.55, -0.97, -1.52, -1.96, -2.30, -2.33, -2.35, -1.29, 1.54, 1.29, 0.60, 0.84, 1.12, 1.24, 1.38, 1.50, 1.64, 1.64, 1.45, 1.08, 0.32, -0.03, -0.19, -0.55))
UHI_Z_REF_M = 583.0   # altitud media de las 9 estaciones (SRTM suavizado 150 m)

# Velocidad normal de marcha por edad (m/min), promedio simple hombres/mujeres de Bohannon & Andrews
# (2011) Physiotherapy 97:182–189 (meta-análisis, 41 estudios): 60–69 1,34/1,24; 70–79 1,26/1,13;
# 80–99 0,97/0,94 m/s. Son velocidades medidas en pruebas cortas; en la calle pueden ser menores
# (sensibilidad con las velocidades anteriores 68/60/52).
WALK_SPEED_BOHANNON = {'60-69': 1.29 * 60, '70-79': 1.195 * 60, '80+': 0.955 * 60}


@dataclass
class SimConfig:
    """
    Parámetros de simulación en un solo objeto. Pasar la misma instancia a
    build_agents(), step() y run() garantiza consistencia dentro de un escenario.
    """

    # ── Ventana temporal ───────────────────────────────────────────────────
    day_start_min: int = 6 * 60        # 06:00
    day_end_min:   int = 22 * 60       # 22:00 (EOD: salidas hasta ~21 h + permanencia + regreso)
    step_min:      int = 1             # minutos por paso

    # ── Fisiología del agente: por tramo de edad ('age') o por vuln_group ('vuln') ─
    # 'age' asigna velocidad y umbral según la edad del agente (columna age_band de
    # la capa invariante); 'vuln' reproduce la versión anterior, que los asignaba
    # según el índice territorial de la manzana. Los valores por edad reutilizan
    # los tres niveles previos — pendiente contrastarlos con literatura por edad.
    physiology_by: str = 'age'
    walk_speed_by_age: dict = field(
        default_factory=lambda: {'60-69': 68.0, '70-79': 60.0, '80+': 52.0}
    )
    threshold_delta_by_age: dict = field(
        default_factory=lambda: {'60-69': 0.0, '70-79': 1.5, '80+': 3.0}
    )

    # ── Umbral del agente: 'delta' (umbral_base − desfase por edad; versión temprana, sin
    # respaldo verificado) o 'niosh' (límite de alerta NIOSH según el gasto metabólico de su
    # caminata, menos una reducción por la menor tolerancia de los adultos mayores).
    #   NIOSH (2016) Criteria for a Recommended Standard, cap. 8: RAL = 59,9 − 14,1·log10 M[W]
    #   (no aclimatados). M = masa × (reposo + costo neto × velocidad):
    #   reposo 2,6 mL O2/kg/min ≈ 0,871 W/kg en mayores (Hall et al. 2013, MSSE);
    #   costo neto 2,64 J/kg/m, sin efecto de la edad (Das Gupta et al. 2021, EJAP);
    #   masa 70 kg (trabajador estándar NIOSH).
    #   Reducción: ~2,5–3,5 °C menos de límite crítico en mayores vs jóvenes (PSU HEAT: Wolf et al.
    #   2023, Commun Earth Environ; Kenney et al. 2025, eBioMedicine). Principal 3,0; sensibilidad 0 y 1,5.
    threshold_mode: str = 'delta'
    niosh_body_mass_kg: float = 70.0
    niosh_rest_w_per_kg: float = 2.6 * 20.1 / 60
    niosh_walk_cost_j_kg_m: float = 2.64
    older_adult_decrement: float = 3.0

    # ── Velocidad de caminata ──────────────────────────────────────────────
    walk_speed_m_min: float = 62.0     # fallback si el grupo no está en el dict
    walk_speed_by_vuln: dict = field(
        default_factory=lambda: {'baja': 68.0, 'media': 60.0, 'alta': 52.0}
    )
    # Refs: Bohannon (1997) Phys Ther; Studenski et al. (2011) JAMA.
    # baja 68 (~4.1 km/h), media 60 (~3.6), alta 52 (~3.1, marcha frágil <1.0 m/s).

    # ── Hora de salida ─────────────────────────────────────────────────────
    # 'eod2012': hora sorteada de la distribución empírica por propósito y minuto
    #            uniforme dentro de la hora. Viajes a pie de personas 60+, días
    #            laborales normales, EOD Santiago 2012 (SECTRA), ponderados por
    #            factor de expansión; sin viajes de regreso a casa.
    #            data/processed/eod2012_pesos_horarios_salida_60mas_caminata.csv
    # 'normal':  normal truncada (supuesto original, sin respaldo empírico).
    dep_mode: str = 'eod2012'
    dep_hours: tuple = tuple(range(6, 21))          # 06:00 … 20:59
    dep_hour_weights: dict = field(
        default_factory=lambda: {
            'salud': (0.032, 0.087, 0.176, 0.164, 0.194, 0.072, 0.061, 0.041,
                      0.031, 0.072, 0.020, 0.031, 0.010, 0.000, 0.010),
            'comercio': (0.000, 0.001, 0.009, 0.056, 0.195, 0.156, 0.137, 0.046,
                         0.018, 0.026, 0.040, 0.146, 0.122, 0.036, 0.011),
            'areas_verdes': (0.002, 0.049, 0.042, 0.030, 0.063, 0.069, 0.081, 0.078,
                             0.060, 0.120, 0.102, 0.087, 0.105, 0.075, 0.036),
        }
    )
    dep_mean_min:  int = 9 * 60        # 09:00  (solo dep_mode='normal')
    dep_std_min:   int = 60
    dep_early_min: int = 7 * 60        # 07:00
    dep_late_min:  int = 12 * 60       # 12:00

    # ── Perfil diurno de T, HR y Rs ────────────────────────────────────────
    # 'era5':     forma horaria media de los días de verano con Tmax >= 30 °C en
    #             Santiago (ERA5 vía Open-Meteo, DJF 2015–2025, 389 días), escalada:
    #             T(h) = T_max − rango_T·(1 − forma_T(h)); HR(h) = HR_min + rango_HR·forma_HR(h);
    #             Rs(h) = Rs_max·forma_Rs(h).
    #             data/processed/era5_perfil_diurno_dias_calurosos_santiago.csv
    # 'sinusoid': sinusoide simétrica con peak a las 14:00 (perfil original).
    diurnal_mode: str = 'era5'
    diurnal_T_range: float = 15.0      # °C, amplitud media Tmin(mañana)→Tmax en días calurosos
    diurnal_RH_range: float = 42.5     # puntos %, HRmax(mañana) − HRmin(tarde)
    diurnal_T_shape: tuple = (
        0.184, 0.135, 0.097, 0.064, 0.042, 0.024, 0.008, 0.000, 0.072, 0.210, 0.372, 0.555,
        0.723, 0.857, 0.946, 0.992, 1.000, 0.969, 0.890, 0.766, 0.607, 0.453, 0.339, 0.255)
    diurnal_RH_shape: tuple = (
        0.755, 0.821, 0.877, 0.922, 0.948, 0.971, 0.990, 1.000, 0.894, 0.732, 0.546, 0.352,
        0.198, 0.085, 0.025, 0.000, 0.005, 0.030, 0.091, 0.190, 0.328, 0.500, 0.633, 0.737)
    diurnal_Rs_shape: tuple = (
        0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.002, 0.070, 0.252, 0.465, 0.665,
        0.831, 0.946, 1.000, 0.989, 0.913, 0.779, 0.603, 0.396, 0.185, 0.028, 0.000, 0.000)

    # ── Permanencia en destino (uniforme, minutos) ─────────────────────────
    dwell_min_min: int = 20
    dwell_max_min: int = 60
    dwell_by_purpose: dict = field(
        default_factory=lambda: {
            'salud':        (45, 90),
            'comercio':     (25, 50),
            'areas_verdes': (15, 40),
        }
    )

    # ── Modelo WBGT ────────────────────────────────────────────────────────
    wbgt_umbral_base: float = 27.0
    # °C — umbral base para adulto mayor, actividad ligera exterior.
    # NIOSH (2016); Kenney & Munce (2003).
    vuln_delta: dict = field(
        default_factory=lambda: {'baja': 0.0, 'media': 1.5, 'alta': 3.0}
    )
    # Reducción de umbral por vulnerabilidad (°C). Kenney & Munce (2003).

    # ── Enfriamiento NDVI (aditivo) ────────────────────────────────────────
    # Con sombra de arbolado explícita (shade_route en walkers), el NDVI solo
    # representa el enfriamiento del aire por vegetación: 1,0 °C máximo
    # (Bowler et al. 2010, ~1 °C de temperatura del aire en parques). Sin sombra
    # explícita, la versión anterior usaba 2,5 °C para cubrir ambos efectos.
    ndvi_alpha: float = 1.0

    # ── WBGT: método y sombra ──────────────────────────────────────────────
    # 'liljegren': WBGT físico (Liljegren et al. 2008, vía pywbgt) a partir de T,
    #              HR, radiación, viento, presión y posición solar; al sol y a la
    #              sombra (radiación × shade_transmittance).
    # 'bom':       fórmula simplificada BoM + corrección solar 0,04·√Rs (anterior).
    wbgt_method: str = 'liljegren'
    shade_transmittance: float = 0.15   # fracción de radiación bajo copa de árbol
    site_lat: float = -33.45
    site_lon: float = -70.65
    ref_date: str = '2019-01-26'        # fecha de referencia para la geometría solar
    utc_offset_h: int = -3              # hora de verano de Chile
    surface_pressure_hpa: float = 949.9 # ERA5, días calurosos
    # Viento medio a 10 m por hora (m/s), días de verano con Tmax >= 30 °C, ERA5 2015–2025.
    # data/processed/era5_viento_presion_dias_calurosos_santiago.csv
    diurnal_wind_10m: tuple = (
        1.21, 0.93, 0.76, 0.77, 0.80, 0.83, 0.86, 0.91, 0.75, 0.89, 1.16, 1.55,
        2.28, 3.00, 3.67, 4.13, 4.39, 4.55, 4.58, 4.28, 3.43, 2.58, 2.05, 1.55)

    # ── Temperatura del aire por agente (variación intraurbana) ─────────────
    # 'none':  todos los agentes usan la temperatura de la ciudad (ERA5).
    # 'field': T_agente(h) = T_ciudad(h) + uhi_bias_by_hour[h] + uhi_beta_by_hour[h] × uhi_x,
    #          con uhi_x (columna de walkers) la anomalía del predictor espacial a lo largo de la
    #          ruta: altitud − altitud media de las estaciones SINCA (m) en la versión principal.
    #          Se conserva el punto de rocío (la HR se recalcula) y se desactiva el enfriamiento
    #          NDVI. Evidencia (9 estaciones SINCA 2003–2025 y Heat Watch 2024): el aire sigue la
    #          altitud (≈ −6,5 °C/km en la tarde) y no la LST; ERA5 aplana el ciclo diario
    #          (sesgo por hora = estaciones − ERA5 en días calurosos).
    uhi_mode: str = 'none'
    uhi_beta_by_hour: tuple = (0.0,) * 24
    uhi_bias_by_hour: tuple = (0.0,) * 24
    # Corrección de la temperatura de la ciudad antes de calcular el WBGT (se conserva el punto de
    # rocío): T_h += temp_bias_table[fila según T_max del día][hora]. Vacío = sin corrección.
    temp_bias_table: tuple = ()
    temp_bias_bins: tuple = ()
    uhi_offset_step: float = 0.25       # °C, grilla de desfases precalculados de WBGT
    uhi_offset_max: float = 6.0         # °C, desfases en [−max, +max]

    # ── Métricas de exposición adicionales (por día, sin arrastre) ──────────
    # Si no está vacío, cada agente registra grados-minuto sobre cada umbral absoluto de WBGT
    # (columnas dm_<umbral>), minutos caminando (walk_min) y WBGT medio al caminar
    # (wbgt_walk_mean). Permite recalcular cualquier umbral o desfase por edad sin re-simular.
    exposure_thresholds: tuple = ()

    # ── Umbrales de clasificación de riesgo (°C·min sobre umbral del agente) ─
    # Solo para risk_level en snapshots/visualización. Los resultados del banco se
    # reportan en continuo (heat_load): estos umbrales no están calibrados contra
    # datos de salud y, con distancias EOD, clasifican a >85% como riesgo alto.
    threshold_med:  float = 30.0
    threshold_high: float = 60.0

    # ── Corrección solar WBGT (Opción B, ISO 7243) ─────────────────────────
    solar_k: float = 0.04
    # WBGT_outdoor = WBGT_shade + solar_k × sqrt(Rs). ~1.2 °C a Rs=850 W/m².

    @property
    def n_steps(self) -> int:
        return (self.day_end_min - self.day_start_min) // self.step_min

    @classmethod
    def principal(cls, **kw):
        """Configuración principal del paper 1: temperatura de la ciudad ERA5-Seamless corregida con la
        tabla estaciones SINCA por hora × tipo de día, + altitud −6,5 °C/km entre 12 y 20 h, sin
        enfriamiento NDVI (walkers con uhi_x = altitud de ruta − UHI_Z_REF_M)."""
        kw.setdefault('walk_speed_by_age', dict(WALK_SPEED_BOHANNON))
        kw.setdefault('threshold_mode', 'niosh')
        return cls(uhi_mode='field', temp_bias_table=TEMP_BIAS_ERA5S, temp_bias_bins=TEMP_BIAS_BINS,
                   uhi_beta_by_hour=tuple(-0.0065 if 12 <= h <= 20 else 0.0 for h in range(24)), **kw)

    @property
    def uhi_offsets(self):
        import numpy as np
        n = int(round(2 * self.uhi_offset_max / self.uhi_offset_step)) + 1
        return np.linspace(-self.uhi_offset_max, self.uhi_offset_max, n)


DEFAULT_CFG = SimConfig()
N_STEPS = DEFAULT_CFG.n_steps
