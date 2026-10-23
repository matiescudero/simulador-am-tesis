# Evidence-based threshold schemes vs the current one, on the 15 real days already simulated (casos_dias_reales_v2).
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = ROOT / 'scenarios' / 'gran_santiago' / 'casos_dias_reales_v2'
# NIOSH 2016 RAL = 59.9 − 14.1 log10 M (unacclimatized). M = resting (older adults 2.6 mL O2/kg/min ≈ 0.87 W/kg)
# + net walking cost 2.64 J/kg/m (Das Gupta et al. 2021) × speed; body mass 70 kg (NIOSH standard worker).
speed = {'60-69': 68, '70-79': 60, '80+': 52}          # m/min, model walking speeds
mass, rest_wkg, cost = 70.0, 2.6 * 20.1 / 60, 2.64
M = {b: mass * (rest_wkg + cost * v / 60) for b, v in speed.items()}
RAL = {b: 59.9 - 14.1 * np.log10(m) for b, m in M.items()}
print('Gasto metabólico M (W):', {b: round(m) for b, m in M.items()})
print('NIOSH RAL (°C WBGT):   ', {b: round(r, 2) for b, r in RAL.items()})
r05 = lambda x: round(x * 2) / 2
SCHEMES = {
    'actual 27/25,5/24': {'60-69': 27.0, '70-79': 25.5, '80+': 24.0},
    'NIOSH RAL (sin ajuste por edad)': {b: r05(RAL[b]) for b in RAL},
    'NIOSH RAL − 1,5 (mayores)': {b: r05(RAL[b] - 1.5) for b in RAL},
    'NIOSH RAL − 3 (mayores, PSU HEAT)': {b: r05(RAL[b] - 3.0) for b in RAL},
    'Guía japonesa, act. ligera (28)': {b: 28.0 for b in RAL},
}
C = pd.read_parquet(OUT / 'umbral_agregados_comuna_edad.parquet')
Cm = C.groupby(['evento', 'dia', 'CUT', 'age_band']).mean(numeric_only=True).reset_index()
manz = pd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet', columns=['MANZENT', 'n_edad_60_mas', 'vuln_group'])
manz['CUT'] = (manz.MANZENT.astype('int64') // 10**9).astype(int)
am = manz.groupby('CUT').n_edad_60_mas.sum()
va = manz.groupby('CUT').apply(lambda d: np.average(d.vuln_group == 'alta', weights=d.n_edad_60_mas + 1e-9))
rows, ref = [], {}
for (ev, dn), g in Cm.groupby(['evento', 'dia']):
    for sname, th in SCHEMES.items():
        tot = sum(g[g.age_band == b].set_index('CUT')[f'dm_{th[b]:.1f}'] for b in th).fillna(0)
        pw = {b: g[g.age_band == b][f'dm_{th[b]:.1f}'].sum() / g[g.age_band == b].n.sum() for b in th}
        burden = tot / am.reindex(tot.index)
        if sname.startswith('actual'):
            ref[(ev, dn)] = burden
        s = burden.to_frame('b').assign(va=va.reindex(burden.index)).sort_values('va')
        rows.append(dict(evento=ev, dia=dn, esquema=sname, nonzero=burden.sum() > 0,
                         r=np.corrcoef(burden, va.reindex(burden.index))[0, 1] if burden.std() > 0 else np.nan,
                         brecha=s.b.tail(5).mean() / max(s.b.head(5).mean(), 1e-9) if burden.sum() > 0 else np.nan,
                         r80_60=pw['80+'] / pw['60-69'] if pw['60-69'] > 0 else np.nan, burden=burden, carga_media=burden.mean()))
R = pd.DataFrame(rows)
R['spearman_vs_actual'] = [spearmanr(x.burden, ref[(x.evento, x.dia)].reindex(x.burden.index))[0] if x.nonzero else np.nan for x in R.itertuples()]
pd.set_option('display.width', 200)
print(R.groupby('esquema', sort=False).agg(dias_con_carga=('nonzero', 'sum'), carga_media=('carga_media', 'median'), r=('r', 'median'),
      brecha=('brecha', 'median'), razon_80_vs_60=('r80_60', 'median'), orden_vs_actual=('spearman_vs_actual', 'median')).round(2).to_string())
print({k: v for k, v in SCHEMES.items()})
