# -*- coding: utf-8 -*-
"""Case studies on REAL heat-wave days: hourly ERA5 (T, RH, radiation, wind) of 3 consecutive days drives the WBGT
profiles (no synthetic diurnal shape), principal air-temperature model (hourly SINCA bias + elevation 12–20 h, no NDVI),
invariant layer v7. 3 seeds per event. Reports day 1 (no carry-over) and day 3 (with nocturnal carry-over)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import SimConfig
from src.simulador.scenario.met_profile import wbgt_profile_from_hourly
from src.simulador.scenario.heat_load import build_agents, run_multiday
SP = Path(__file__).parent
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'casos_dias_reales_v3'
OUT.mkdir(parents=True, exist_ok=True)

cfg = SimConfig.principal()
era = pd.read_parquet(SP / 'era5s_hourly_utc_1996_2026.parquet').set_index('time_utc')          # ERA5-Seamless
era.index = era.index.tz_localize('UTC').tz_convert('America/Santiago').tz_localize(None)      # official local clock
EVENTS = {'ene-2019': '2019-01-26', 'dic-2022': '2022-12-10', 'feb-2023': '2023-02-08',
          'ene/feb-2024': '2024-02-01', 'feb-2025': '2025-02-06'}           # first of the 3 hottest consecutive days
h0, h1 = cfg.day_start_min // 60, cfg.day_end_min // 60
hours = np.arange(h0, h1 + 1)


def profiles(first_day):
    out, info = [], []
    for k in range(3):
        d = pd.Timestamp(first_day) + pd.Timedelta(days=k)
        x = era.loc[d.strftime('%Y-%m-%d')].iloc[h0:h1 + 1]
        out.append(wbgt_profile_from_hourly(hours, x.temperature_2m.values, x.relative_humidity_2m.values,
                                            x.shortwave_radiation.values, cfg, wind_h=x.wind_speed_10m.values / 3.6,
                                            date=d.strftime('%Y-%m-%d')))
        info.append(f'{d.date()} Tmax {x.temperature_2m.max():.1f} HRmin {x.relative_humidity_2m.min():.0f} Rsmax {x.shortwave_radiation.max():.0f}')
    return out, info


manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'ndvi_mean', 'n_edad_60_mas', 'vuln_group'])
nmin, nmax = manz.ndvi_mean.min(), manz.ndvi_mean.max()
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
w = pd.read_parquet(ROOT / 'artifacts/gran_santiago_1a1_v7/walkers.parquet')
w['CUT'] = (w.MANZENT.astype('int64') // 10**9).astype(int)

rows, per_comuna, per_block = [], {}, {}
for ev, first in EVENTS.items():
    prof, info = profiles(first)
    print(ev, '|', ' ; '.join(info), flush=True)
    for seed in [5, 11, 22]:
        a = build_agents(w, nmin, nmax, config=cfg, seed=seed)
        _, _, days = run_multiday(a, prof, config=cfg, seed=seed, snapshot_every=None)
        for dn in [1, 3]:
            d = days[dn - 1]
            c = d.groupby('CUT').agg(n=('heat_load', 'size'), heat=('heat_load', 'mean'))
            c['burden'] = c.n * c.heat / am.reindex(c.index)
            s = c.assign(va=va.reindex(c.index)).sort_values('va')
            byage = d.groupby('age_band').heat_load.mean()
            rows.append(dict(evento=ev, dia=dn, semilla=seed, calor_medio=d.heat_load.mean(),
                             frac_con_calor=(d.heat_load > 0).mean(), edad_80_vs_60=byage['80+'] / max(byage['60-69'], 1e-9),
                             r_carga_vuln=np.corrcoef(c.burden, va.reindex(c.index))[0, 1],
                             brecha_top5_bottom5=s.burden.tail(5).mean() / s.burden.head(5).mean()))
            per_comuna[(ev, dn, seed)] = c.burden
            if dn == 3:
                per_block[(ev, seed)] = d.groupby('MANZENT').heat_load.sum()
R = pd.DataFrame(rows)
R.to_csv(OUT / 'resumen_eventos.csv', index=False)
pd.set_option('display.width', 220)
print(R.groupby(['evento', 'dia']).mean(numeric_only=True).drop(columns='semilla').round(3).to_string())
C = pd.DataFrame({f'{ev}|d{dn}|s{s}': v for (ev, dn, s), v in per_comuna.items()})
C.to_csv(OUT / 'carga_por_comuna.csv')
B = pd.DataFrame({f'{ev}|s{s}': v for (ev, s), v in per_block.items()}).fillna(0)
B.to_parquet(OUT / 'carga_por_manzana_dia3.parquet')
# ranking stability across events (day 3, mean of seeds)
M = pd.DataFrame({ev: pd.concat([per_comuna[(ev, 3, s)] for s in [5, 11, 22]], axis=1).mean(axis=1) for ev in EVENTS})
print('\nSpearman entre eventos (orden de comunas, día 3):')
print(M.corr(method='spearman').round(2).to_string())
