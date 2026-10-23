# -*- coding: utf-8 -*-
"""Temporal validation v2 — models, exactly as fixed in protocolo_validacion_temporal_v2.md (+ amendment 1).
Set DRY=1 to only check that data and code run (prints shapes, no estimates)."""
import os, sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
sys.path.insert(0, str(ROOT))
from src.simulador.scenario.sim_config import SimConfig
V = ROOT / 'scenarios' / 'gran_santiago' / 'validacion_v2'
DRY = os.environ.get('DRY') == '1'
BANDS = ['60-69', '70-79', '80+']

# ── exposure ──
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(V / 'mes_*.parquet')))])
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas'])
AM = manz.n_edad_60_mas.sum()
grid = np.round(np.arange(20, 32.01, 0.5), 1)
city = E.groupby(['fecha', 'age_band'])[[f'dm_{t:.1f}' for t in grid] + ['heat_load', 'n']].sum()


def burden(th_by_band):
    """City degree-minutes per older adult with a threshold per age band (linear interpolation on the 0.5 °C grid)."""
    tot = 0
    for b, th in th_by_band.items():
        sub = city.xs(b, level='age_band')
        lo = np.clip(np.floor(th * 2) / 2, 20, 32); hi = np.clip(lo + 0.5, 20, 32); f = (th - lo) / 0.5
        tot = tot + sub[f'dm_{lo:.1f}'] * (1 - f) + sub[f'dm_{hi:.1f}'] * f
    return tot / AM


P = SimConfig.principal()
M = {b: P.niosh_body_mass_kg * (P.niosh_rest_w_per_kg + P.niosh_walk_cost_j_kg_m * P.walk_speed_by_age[b] / 60) for b in BANDS}
RAL = {b: 59.9 - 14.1 * np.log10(M[b]) for b in BANDS}
IDX = {'principal (NIOSH − 3)': city.groupby(level='fecha').heat_load.sum() / AM,
       'NIOSH − 1,5': burden({b: RAL[b] - 1.5 for b in BANDS}),
       'NIOSH sin ajuste': burden(RAL),
       'antiguo 27/25,5/24': burden({'60-69': 27.0, '70-79': 25.5, '80+': 24.0}),
       'sin umbral (sobre 20 °C)': burden({b: 20.0 for b in BANDS})}
for th in range(22, 29):
    IDX[f'uniforme {th} °C'] = burden({b: float(th) for b in BANDS})
day = E.groupby('fecha')[['T_max', 'wbgt_sun_max']].first()
X = pd.DataFrame(IDX).join(day)

# ── outcome ──
D = pd.read_parquet(V / 'muertes_diarias.parquet')
full = X.reindex(pd.date_range(X.index.min(), X.index.max()))
lag = full.rolling(3, min_periods=3).mean().add_suffix('_l02')        # lag 0–2 on the calendar (gaps → NaN)
d = D.join(lag, how='inner')
d = d[d.index.month.isin([11, 12, 1, 2, 3]) & ~d.index.year.isin([2020, 2021, 2022])].dropna(subset=['T_max_l02'])
d['season'] = np.where(d.index.month >= 11, d.index.year + 1, d.index.year)
d['dos'] = (d.index.values - pd.to_datetime((d.season - 1).astype(str) + '-11-01').values).astype('timedelta64[D]').astype(int)
d['t'] = (d.index - d.index.min()).days
d['dow'] = d.index.dayofweek
print(f'días analizables: {len(d)} | temporadas: {d.season.nunique()} | índices: {len(IDX)}')
if DRY:
    print('DRY: columnas', [c for c in d.columns][:12], '...'); sys.exit()
TEST = os.environ.get('TEST') == '1'
if TEST:   # code check only: outcomes replaced by random Poisson noise, results are meaningless
    rng = np.random.default_rng(0)
    for c in [c for c in d.columns if c.startswith('deaths')]:
        d[c] = rng.poisson(max(d[c].mean(), 1), len(d))

CONF = 'cr(t, df=10) + cr(dos, df=4) + C(dow)'
fam = sm.families.Poisson()


def q(name):
    return f'Q("{name}")'


def analyse(df, outcome, idx_col, label, quiet=False):
    if len(df) < 100 or df.season.nunique() < 3:
        return dict(analisis=label, desenlace=outcome, indice=idx_col.replace('_l02', ''), nota='sin datos suficientes')
    terms ={'M0': '', 'M1': ' + cr(T_max_l02, df=3)', 'M2': f' + {q(idx_col)}',
             'M3': f' + cr(T_max_l02, df=3) + {q(idx_col)}', 'M4': ' + cr(wbgt_sun_max_l02, df=3)'}
    Xs = {k: patsy.dmatrix(CONF + v, df, return_type='dataframe') for k, v in terms.items()}
    y = df[outcome].values
    fits = {k: sm.GLM(y, X, family=fam).fit(scale='X2') for k, X in Xs.items()}
    cv = {k: 0.0 for k in terms}
    for s in df.season.unique():
        tr, te = (df.season != s).values, (df.season == s).values
        for k, X in Xs.items():
            f = sm.GLM(y[tr], X.values[tr], family=fam).fit()
            cv[k] += fam.deviance(y[te], f.predict(X.values[te]))
    col = [c for c in fits['M2'].params.index if idx_col in c][0]
    b, se = fits['M2'].params[col], fits['M2'].bse[col]
    iqr = np.subtract(*np.percentile(df[idx_col], [75, 25]))
    F = (fits['M1'].deviance - fits['M3'].deviance) / fits['M3'].scale
    pF = stats.f.sf(F, 1, fits['M3'].df_resid)
    out = dict(analisis=label, desenlace=outcome, indice=idx_col.replace('_l02', ''),
               RR_IQR=np.exp(b * iqr), IC_lo=np.exp((b - 1.96 * se) * iqr), IC_hi=np.exp((b + 1.96 * se) * iqr),
               p=fits['M2'].pvalues[col], F_M3vsM1=F, p_F=pF,
               cv_M1=cv['M0'] - cv['M1'], cv_M2=cv['M0'] - cv['M2'], cv_M3=cv['M0'] - cv['M3'], cv_M4=cv['M0'] - cv['M4'])
    out['C1_asociacion'] = out['IC_lo'] > 1
    out['C2_predice_igual_o_mejor_que_Tmax'] = out['cv_M2'] >= out['cv_M1']
    out['C3_agrega_sobre_Tmax'] = pF < 0.05
    return out


rows = []
P_IDX = 'principal (NIOSH − 3)_l02'
rows.append(analyse(d, 'deaths', P_IDX, 'PRINCIPAL'))
for g in ['60-74', '75-84', '85+']:
    rows.append(analyse(d, f'deaths_{g}', P_IDX, 'secundario: edad'))
for g in ['Hombre', 'Mujer']:
    rows.append(analyse(d, f'deaths_sexo_{g}', P_IDX, 'secundario: sexo'))
for g in ['casa', 'no_casa']:
    rows.append(analyse(d, f'deaths_{g}', P_IDX, 'secundario: lugar'))
for a, b_ in [(1997, 2010), (2011, 2026)]:
    rows.append(analyse(d[(d.index.year >= a) & (d.index.year <= b_)], 'deaths', P_IDX, f'secundario: período {a}–{b_}'))
for k in IDX:
    if k.startswith('principal'):
        continue
    rows.append(analyse(d, 'deaths', f'{k}_l02', 'sensibilidad: índice'))
R = pd.DataFrame(rows)
R.to_csv(V / ('TEST_resultados.csv' if TEST else 'resultados_validacion_v2.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(R.round(4).to_string(index=False))
