"""
Perfil WBGT diurno desde variables meteorológicas del escenario.

Movido de src/simulation.py. `make_wbgt_profile` genera el perfil de un día a
partir de (T_max, HR_min, Rs_max); `make_wbgt_profiles_multiday` replica el
perfil para los N días consecutivos del banco operacional (mismos valores met,
el carry-over inter-día lo maneja run_multiday con decay nocturno).
"""
from __future__ import annotations

import numpy as np

from .sim_config import SimConfig, DEFAULT_CFG


def wbgt_from_meteo(T, HR, Rs=None, config: SimConfig = DEFAULT_CFG) -> np.ndarray:
    """
    WBGT (°C) — fórmula simplificada (Australian BoM) + corrección solar
    opcional (Opción B, ISO 7243).

    T : temperatura del aire (°C) · HR : humedad relativa (%) · Rs : radiación
    solar global (W/m², opcional).
    """
    T  = np.asarray(T,  dtype=float)
    HR = np.asarray(HR, dtype=float)
    e  = (HR / 100.0) * 6.105 * np.exp(17.27 * T / (237.7 + T))   # presión vapor (hPa)
    wbgt_shade = 0.567 * T + 0.393 * e + 3.94
    if Rs is None:
        return wbgt_shade
    return wbgt_shade + config.solar_k * np.sqrt(np.maximum(np.asarray(Rs, dtype=float), 0.0))


def make_wbgt_profile(T_max: float,
                      HR_min: float,
                      Rs_max: float,
                      config: SimConfig = DEFAULT_CFG) -> np.ndarray:
    """
    Perfiles WBGT al sol y a la sombra, a resolución de 1 minuto, desde un día
    sintético (T_max, HR_min, Rs_max).

    config.diurnal_mode:
      'era5'     forma horaria empírica de los días calurosos de Santiago
                 (T peak ~16:00, mínimo ~07:00, amplitud 15 °C; ver SimConfig).
      'sinusoid' ciclo sinusoidal simétrico, T peak 14:00, amplitud 12 °C.
    config.wbgt_method: 'liljegren' (físico) | 'bom' (fórmula simplificada).
    La sombra usa la radiación × config.shade_transmittance.

    Returns: (2, n_steps) sol/sombra (°C); con config.uhi_mode='field',
    (n_desfases, 2, n_steps), un perfil por desfase de temperatura del aire.
    """
    hours, T_h, HR_h, Rs_h = diurnal_hourly(T_max, HR_min, Rs_max, config)
    return wbgt_profile_from_hourly(hours, T_h, HR_h, Rs_h, config)


def diurnal_hourly(T_max: float, HR_min: float, Rs_max: float, config: SimConfig = DEFAULT_CFG):
    """Ciclo horario sintético (horas locales, T, HR, Rs) del día simulado."""
    h_start = config.day_start_min // 60
    h_end   = config.day_end_min   // 60
    hours   = np.arange(h_start, h_end + 1, dtype=float)

    if config.diurnal_mode == 'era5':
        idx  = hours.astype(int) % 24
        T_h  = T_max - config.diurnal_T_range * (1.0 - np.asarray(config.diurnal_T_shape)[idx])
        HR_h = np.clip(HR_min + config.diurnal_RH_range * np.asarray(config.diurnal_RH_shape)[idx],
                       0.0, 100.0)
        Rs_h = Rs_max * np.asarray(config.diurnal_Rs_shape)[idx]
    elif config.diurnal_mode == 'sinusoid':
        T_min  = T_max - 12.0
        T_mean = (T_max + T_min) / 2.0
        T_amp  = (T_max - T_min) / 2.0
        T_h    = T_mean + T_amp * np.sin(2 * np.pi * (hours - 8.0) / 24.0)

        HR_max  = HR_min + 40.0
        HR_mean = (HR_max + HR_min) / 2.0
        HR_amp  = (HR_max - HR_min) / 2.0
        HR_h    = np.clip(HR_mean - HR_amp * np.sin(2 * np.pi * (hours - 8.0) / 24.0), 10.0, 100.0)

        h_rise, h_set = 7.0, 20.0
        Rs_h = np.where(
            (hours >= h_rise) & (hours <= h_set),
            Rs_max * np.sin(np.pi * (hours - h_rise) / (h_set - h_rise)),
            0.0,
        )
    else:
        raise ValueError(f'diurnal_mode desconocido: {config.diurnal_mode!r}')
    return hours, T_h, HR_h, Rs_h


def wbgt_profile_from_hourly(hours, T_h, HR_h, Rs_h, config: SimConfig = DEFAULT_CFG,
                             wind_h=None, date: str | None = None) -> np.ndarray:
    """
    Perfil WBGT sol/sombra a 1 minuto desde series horarias (horas locales del día
    simulado). Sirve tanto para días sintéticos como para días reales (ERA5 horario,
    con su viento `wind_h` y su fecha `date` para la geometría solar).

    Con config.uhi_mode='field' devuelve (n_desfases, 2, n_steps): el WBGT para cada
    desfase δ de config.uhi_offsets, con T + δ y el mismo punto de rocío.
    """
    hours = np.asarray(hours, dtype=float)
    T_h, HR_h, Rs_h = (np.asarray(v, dtype=float) for v in (T_h, HR_h, Rs_h))
    hours_min = (hours - config.day_start_min // 60) * 60
    steps = np.arange(config.n_steps)
    es = lambda t: np.exp(17.27 * t / (237.7 + t))        # presión de saturación (Magnus, sin constante)

    if config.temp_bias_table:
        # Corrección de la temperatura de la ciudad (estaciones − reanálisis) según la hora y el tipo de
        # día (T_max del día), conservando la presión de vapor.
        row = np.asarray(config.temp_bias_table[int(np.searchsorted(config.temp_bias_bins, T_h.max(), side='right'))])
        vap0 = np.clip(HR_h, 1.0, 100.0) / 100.0 * es(T_h)
        T_h = T_h + row[hours.astype(int) % 24]
        HR_h = np.clip(100.0 * vap0 / es(T_h), 1.0, 100.0)

    def one(T, HR):
        Rs_shade = Rs_h * config.shade_transmittance
        if config.wbgt_method == 'liljegren':
            sun_h = wbgt_liljegren(T, HR, Rs_h, hours, config, wind=wind_h, date=date)
            shade_h = wbgt_liljegren(T, HR, Rs_shade, hours, config, wind=wind_h, date=date)
        elif config.wbgt_method == 'bom':
            sun_h = wbgt_from_meteo(T, HR, Rs_h, config)
            shade_h = wbgt_from_meteo(T, HR, Rs_shade, config)
        else:
            raise ValueError(f'wbgt_method desconocido: {config.wbgt_method!r}')
        return np.vstack([np.interp(steps, hours_min, sun_h), np.interp(steps, hours_min, shade_h)])

    if config.uhi_mode == 'none':
        return one(T_h, HR_h)
    if config.uhi_mode != 'field':
        raise ValueError(f'uhi_mode desconocido: {config.uhi_mode!r}')
    vap =np.clip(HR_h, 1.0, 100.0) / 100.0 * es(T_h)      # presión de vapor, se conserva con el desfase
    return np.stack([one(T_h + d, np.clip(100.0 * vap / es(T_h + d), 1.0, 100.0)) for d in config.uhi_offsets])


def wbgt_liljegren(T, HR, Rs, hours, config: SimConfig = DEFAULT_CFG, wind=None, date: str | None = None) -> np.ndarray:
    """WBGT exterior (°C) por el método de Liljegren et al. (2008), vía pywbgt.
    `wind` (m/s a 10 m, por hora) y `date` (geometría solar) reemplazan a los de config si se dan."""
    import pandas as pd
    import pywbgt
    from pywbgt.liljegren import units

    T, HR, Rs = (np.asarray(v, dtype=float) for v in (T, HR, Rs))
    hours = np.asarray(hours)
    n = len(hours)
    g = 17.27 * T / (237.7 + T) + np.log(np.clip(HR, 1.0, 100.0) / 100.0)   # punto de rocío (Magnus)
    td = 237.7 * g / (17.27 - g)
    when = pd.DatetimeIndex(pd.Timestamp(date or config.ref_date)
                            + pd.to_timedelta(hours - config.utc_offset_h, unit='h'))   # a UTC
    wind = (np.asarray(wind, dtype=float) if wind is not None
            else np.asarray(config.diurnal_wind_10m)[hours.astype(int) % 24])
    out = pywbgt.liljegrenWBGT(
        when, np.full(n, config.site_lat), np.full(n, config.site_lon),
        Rs * units('W/m**2'), np.full(n, config.surface_pressure_hpa) * units('hPa'),
        T * units('degC'), td * units('degC'), wind * units('m/s'),
        zspeed=10 * units('m'), urban=np.ones(n))
    return out['Twbg'].to('degC').magnitude


def make_wbgt_profiles_multiday(T_max: float,
                                HR_min: float,
                                Rs_max: float,
                                n_dias: int = 3,
                                config: SimConfig = DEFAULT_CFG) -> list:
    """
    Lista de N perfiles WBGT idénticos, cada uno de forma (2, n_steps) sol/sombra
    (un escenario del banco = mismos valores met en N días consecutivos). El
    acumulado inter-día lo maneja run_multiday con el decay nocturno.
    """
    profile = make_wbgt_profile(T_max, HR_min, Rs_max, config)
    return [profile for _ in range(n_dias)]
