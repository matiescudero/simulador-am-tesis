# -*- coding: utf-8 -*-
"""Revision round 2, R2.3 — out-of-sample validation of the mobility generator within EOD 2012 (protocolo_revision2.md).
5-fold cross-validation by HOUSEHOLD (seed 2026), expansion weights kept. Persons 60+ located within 50 m of a census
block, as in the model. Levels:
  A participation: access logit (same specification) fitted on 4 folds, evaluated on the held-out fold
  B distributions: purpose | vulnerability, straight-line distance (target draws), departure hour | purpose
  C destination geography: for every held-out walking trip, the model's destination rule (facility of the trip purpose
    closest to a distance drawn from the training table) vs the observed destination; reference: nearest facility.
Validation mode: held-out EOD respondents and trips, NOT the 2024 census population. Run with the system python (pyodbc)."""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import pyodbc, statsmodels.api as sm
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance, spearmanr
ROOT = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\REPOSITORIOS\simulador-am-tesis')
OUT = Path(__file__).resolve().parent
DB = Path(r'C:\Users\mbell\Desktop\UNIVERSIDAD\DOCTORADO\TESIS\DATOS\EOD\EOD GRAN SANTIAGO\base_datos_eodStgo_2012\base_datos_eodStgo_2012.accdb')
PURPOSES = {'de salud': 'salud', 'de compras': 'compras_tramites', 'trámites': 'compras_tramites', 'buscar o dejar algo': 'compras_tramites',
            'recreación': 'social_recreacion', 'visitar a alguien': 'social_recreacion', 'buscar o dejar a alguien': 'social_recreacion',
            'comer o tomar algo': 'social_recreacion'}
MODEL_P = {'salud': 'salud', 'compras_tramites': 'comercio', 'social_recreacion': 'areas_verdes'}
K, SEED, MAXD = 5, 2026, 3000.0
rng = np.random.default_rng(SEED)
to32719 = lambda x, y: gpd.GeoSeries(gpd.points_from_xy(x, y), crs='EPSG:24879').to_crs(32719)

# ── data ──
cn = pyodbc.connect(r'DRIVER={Microsoft Access Driver (*.mdb, *.accdb)};DBQ=' + str(DB) + ';')
per = pd.read_sql("""SELECT P.Hogar, P.Persona, (2012 - P.AnoNac) AS edad, P.Factor_LaboralNormal AS w,
                            H.DirCoordX AS x, H.DirCoordY AS y, H.NumVeh AS nveh
                     FROM [Persona] AS P LEFT JOIN [Hogar] AS H ON P.Hogar = H.Hogar WHERE (2012 - P.AnoNac) >= 60""", cn)
trips = pd.read_sql("""SELECT V.Hogar, V.Persona, V.OrigenCoordX AS ox, V.OrigenCoordY AS oy, V.DestinoCoordX AS dx, V.DestinoCoordY AS dy,
                              V.HoraIni AS hora, V.FactorLaboralNormal AS wt, MA.Modo AS modo, P2.Proposito AS prop
                       FROM ([Viaje] AS V LEFT JOIN [Modo Agregado] AS MA ON V.ModoAgregado = MA.ID)
                            LEFT JOIN [Proposito] AS P2 ON V.Proposito = P2.Id""", cn)
per = per[per.w.notna() & per.x.notna()].copy()
manz = gpd.read_parquet(ROOT / 'data/processed/censo/manzanas_gran_santiago_sim.parquet')[['MANZENT', 'vuln_group', 'geometry']].to_crs(32719)
pts = gpd.GeoDataFrame(per, geometry=to32719(per.x, per.y).values, crs=32719)
j = gpd.sjoin_nearest(pts, manz, how='inner', max_distance=50.0)
per = pd.DataFrame(j[~j.index.duplicated()].drop(columns=['geometry', 'index_right']))
per['age_band'] = pd.cut(per.edad, [60, 70, 80, 200], right=False, labels=['60-69', '70-79', '80+']).astype(str)
per['car'] = (per.nveh.fillna(0) > 0).astype(float)
per['CUT'] = (per.MANZENT.astype('int64') // 10**9).astype(int)
hx = to32719(per.x, per.y); per['hx'], per['hy'] = hx.x.values, hx.y.values
trips['purpose'] = trips.prop.astype(str).str.strip().str.lower().map(PURPOSES)
walk = trips[trips.modo.astype(str).str.strip().eq('Caminata') & trips.purpose.notna()].copy()
walk = walk.merge(per[['Hogar', 'Persona', 'vuln_group', 'w', 'CUT']], on=['Hogar', 'Persona'], how='inner')
nw = walk.groupby(['Hogar', 'Persona']).size().rename('n')
per = per.join(nw, on=['Hogar', 'Persona']); per['walks'] = per.n.fillna(0) > 0
com = gpd.read_file(ROOT / 'data/raw/comercio_gran_santiago.gpkg').to_crs(32719)
g = com.geometry if com.geom_type.eq('Point').all() else com.geometry.representative_point()
per['ln_d10'] = np.log(np.maximum(cKDTree(np.c_[g.x, g.y]).query(np.c_[per.hx, per.hy], k=10)[0][:, -1], 1.0))
fac = {'salud': gpd.read_file(ROOT / 'data/raw/establecimientos_salud_gran_santiago.gpkg').to_crs(32719),
       'comercio': com, 'areas_verdes': gpd.read_file(ROOT / 'data/processed/destinations/verdes_points_gran_santiago.gpkg').to_crs(32719)}
fac = {k: (v.geometry if v.geom_type.eq('Point').all() else v.geometry.representative_point()) for k, v in fac.items()}
trees = {k: cKDTree(np.c_[v.x, v.y]) for k, v in fac.items()}
comunas = gpd.read_parquet(ROOT / 'data/raw/Cartografía_censo2024_R13_Comunal.parquet').to_crs(32719)
cut_col = [c for c in comunas.columns if c.upper() in ('CUT', 'COD_COMUNA', 'CODIGO_COMUNA')][0]
comunas = gpd.GeoDataFrame({cut_col: comunas[cut_col].values}, geometry=comunas.geometry.values, crs=comunas.crs)
print(f'personas 60+ ubicadas: {len(per):,} ({per.Hogar.nunique():,} hogares) | viajes a pie 3 propósitos: {len(walk):,}', flush=True)

hh = per.Hogar.unique(); fold_of = dict(zip(rng.permutation(hh), np.arange(len(hh)) % K))
per['fold'] = per.Hogar.map(fold_of); walk['fold'] = walk.Hogar.map(fold_of)
XCOLS = ['ln_d10', 'car', 'vuln_media', 'vuln_alta', 'age_70_79', 'age_80']
per['vuln_media'] = (per.vuln_group == 'media').astype(float); per['vuln_alta'] = (per.vuln_group == 'alta').astype(float)
per['age_70_79'] = (per.age_band == '70-79').astype(float); per['age_80'] = (per.age_band == '80+').astype(float)

# ── A. participation ──
per['p_hat'] = np.nan
for f in range(K):
    tr, te = per.fold != f, per.fold == f
    m = sm.GLM(per.loc[tr, 'walks'].astype(float), sm.add_constant(per.loc[tr, XCOLS]), family=sm.families.Binomial(),
               freq_weights=(per.loc[tr, 'w'] / per.loc[tr, 'w'].mean())).fit()
    per.loc[te, 'p_hat'] = m.predict(sm.add_constant(per.loc[te, XCOLS], has_constant='add'))
wavg = lambda v, w: float(np.average(v, weights=w))
y = per.walks.astype(float)
brier = wavg((per.p_hat - y) ** 2, per.w); brier0 = wavg((wavg(y, per.w) - y) ** 2, per.w)
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(y, per.p_hat, sample_weight=per.w)
rows = [dict(group='all', level='all', n=len(per), observed=wavg(y, per.w), predicted=wavg(per.p_hat, per.w))]
for col in ['age_band', 'vuln_group', 'car', 'CUT']:
    for lv, d in per.groupby(col):
        rows.append(dict(group=col, level=lv, n=len(d), observed=wavg(d.walks, d.w), predicted=wavg(d.p_hat, d.w)))
part = pd.DataFrame(rows)
per['dec'] = pd.qcut(per.p_hat, 10, labels=False, duplicates='drop')
cal = per.groupby('dec').apply(lambda d: pd.Series({'n': len(d), 'predicted': wavg(d.p_hat, d.w), 'observed': wavg(d.walks, d.w)})).reset_index()
part = pd.concat([part, cal.assign(group='calibration_decile', level=cal.dec).drop(columns='dec')], ignore_index=True)
part.to_csv(OUT / 'eod_cv_participation.csv', index=False)
cm = part[part.group == 'CUT']
summA = dict(brier=brier, brier_null=brier0, auc=auc, obs=rows[0]['observed'], pred=rows[0]['predicted'],
             cut_mae_pp=100 * np.average(np.abs(cm.observed - cm.predicted), weights=cm.n),
             cut_r=np.corrcoef(cm.observed, cm.predicted)[0, 1])

# ── B and C ──
wd = walk[walk[['ox', 'oy', 'dx', 'dy']].notna().all(axis=1)].copy()
wd['dist'] = np.hypot(wd.ox - wd.dx, wd.oy - wd.dy)
wd = wd[(wd.dist > 0) & (wd.dist <= MAXD)].copy()
o = to32719(wd.ox, wd.oy); dd_ = to32719(wd.dx, wd.dy)
wd['x0'], wd['y0'], wd['x1'], wd['y1'] = o.x.values, o.y.values, dd_.x.values, dd_.y.values
wd['dgroup'] = np.where(wd.purpose == 'compras_tramites', wd.vuln_group, 'todas')


def assign(te, tr, rng_):
    """Model destination rule (and nearest-facility reference) for held-out trips, distances drawn from training trips."""
    te = te.copy(); tgt = np.empty(len(te))
    for (p_, gr), idx in te.groupby(['purpose', 'dgroup']).groups.items():
        s = tr[(tr.purpose == p_) & (tr.dgroup == gr)]
        s = s if len(s) else tr[tr.purpose == p_]
        pos = te.index.get_indexer(idx)
        tgt[pos] = rng_.choice(s.dist.values, size=len(idx), p=(s.wt / s.wt.sum()).values) * rng_.uniform(0.9, 1.1, len(idx))
    te['target'] = tgt
    for p_, idx in te.groupby('purpose').groups.items():
        pos = te.index.get_indexer(idx); tree = trees[MODEL_P[p_]]
        xy = np.c_[te.x0.values[pos], te.y0.values[pos]]
        k = min(1024, tree.n); dk, ik = tree.query(xy, k=k)
        pick = ik[np.arange(len(pos)), np.abs(dk - tgt[pos, None]).argmin(axis=1)]
        te.loc[idx, 'sx'], te.loc[idx, 'sy'] = tree.data[pick, 0], tree.data[pick, 1]
        dn, inn = tree.query(xy, k=1)
        te.loc[idx, 'nx'], te.loc[idx, 'ny'] = tree.data[inn, 0], tree.data[inn, 1]
    return te


B, sims = [], []
for f in range(K):
    tr, te = wd[wd.fold != f], wd[wd.fold == f].copy()
    # purpose | vulnerability (training) vs held-out
    ptr = tr.groupby(['vuln_group', 'purpose']).wt.sum(); ptr = ptr / ptr.groupby(level=0).transform('sum')
    pte_obs = te.groupby('purpose').wt.sum() / te.wt.sum()
    pte_pred = te.groupby('vuln_group').wt.sum().pipe(lambda s: (ptr * s.reindex(ptr.index.get_level_values(0)).values).groupby(level=1).sum() / s.sum())
    tvd_p = 0.5 * np.abs(pte_obs.reindex(pte_pred.index).fillna(0) - pte_pred).sum()
    # departure hour | purpose
    htr = tr.assign(h=pd.to_datetime(tr.hora).dt.hour).dropna(subset=['h'])
    hte = te.assign(h=pd.to_datetime(te.hora).dt.hour).dropna(subset=['h'])
    tvd_h, tvd_h_ref = [], []
    for p_, g_ in hte.groupby('purpose'):
        a = g_.groupby('h').wt.sum() / g_.wt.sum(); b = htr[htr.purpose == p_].groupby('h').wt.sum(); b = b / b.sum()
        u = a.index.union(b.index)
        tvd_h.append(0.5 * np.abs(a.reindex(u).fillna(0) - b.reindex(u).fillna(0)).sum())
        # sampling-noise reference: TVD between two samples of the same sizes drawn from the pooled distribution
        pool = pd.concat([g_[['h', 'wt']], htr[htr.purpose == p_][['h', 'wt']]])
        pp = pool.groupby('h').wt.sum(); pp = pp / pp.sum(); ref = []
        for _ in range(200):
            s1 = rng.choice(pp.index, size=len(g_), p=pp.values); s2 = rng.choice(pp.index, size=(htr.purpose == p_).sum(), p=pp.values)
            c1 = pd.Series(s1).value_counts(normalize=True); c2 = pd.Series(s2).value_counts(normalize=True)
            ref.append(0.5 * np.abs(c1.reindex(pp.index).fillna(0) - c2.reindex(pp.index).fillna(0)).sum())
        tvd_h_ref.append(float(np.mean(ref)))
    te = assign(te, tr, rng)
    B.append(dict(fold=f, tvd_purpose=tvd_p, tvd_hour_mean=float(np.mean(tvd_h)), tvd_hour_noise_ref=float(np.mean(tvd_h_ref)),
                  w1_target_obs=wasserstein_distance(te.target, te.dist, te.wt, te.wt)))
    sims.append(te)
B = pd.DataFrame(B)
S = pd.concat(sims)
S['dist_sim'] = np.hypot(S.sx - S.x0, S.sy - S.y0); S['dist_near'] = np.hypot(S.nx - S.x0, S.ny - S.y0)


def comuna_of(x, y):
    p = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=32719)
    jj = gpd.sjoin(p, comunas[[cut_col, 'geometry']], how='left', predicate='within')
    return jj[~jj.index.duplicated()][cut_col].values


S['c0'] = comuna_of(S.x0, S.y0); S['c_obs'] = comuna_of(S.x1, S.y1); S['c_sim'] = comuna_of(S.sx, S.sy); S['c_near'] = comuna_of(S.nx, S.ny)


def flows_metrics(a, b, w):
    fa, fb = w.groupby(a).sum(), w.groupby(b).sum()
    u = fa.index.union(fb.index); fa, fb = fa.reindex(u).fillna(0), fb.reindex(u).fillna(0)
    return spearmanr(fa, fb).correlation, 2 * np.minimum(fa, fb).sum() / (fa.sum() + fb.sum())


cell = lambda x, y: (np.floor(x / 1000)).astype(int).astype(str) + '_' + (np.floor(y / 1000)).astype(int).astype(str)
od_obs = S.c0.astype(str) + '>' + S.c_obs.astype(str)
C = []
for name, cx, cy, cc, dist in [('model_rule', S.sx, S.sy, S.c_sim, S.dist_sim), ('nearest_facility', S.nx, S.ny, S.c_near, S.dist_near)]:
    sp_od, cpc_od = flows_metrics(od_obs.values, (S.c0.astype(str) + '>' + pd.Series(cc).astype(str)).values, S.wt.reset_index(drop=True))
    sp_g, cpc_g = flows_metrics(cell(S.x1, S.y1).values, cell(cx, cy).values, S.wt.reset_index(drop=True))
    C.append(dict(destination_rule=name, n_trips=len(S), spearman_od_comuna=sp_od, cpc_od_comuna=cpc_od, spearman_dest_1km=sp_g, cpc_dest_1km=cpc_g,
                  intra_comuna_obs=wavg(S.c0 == S.c_obs, S.wt), intra_comuna_sim=wavg(S.c0 == cc, S.wt),
                  median_dist_obs=float(np.median(S.dist)), median_dist_sim=float(np.median(dist)),
                  w1_distance=wasserstein_distance(dist, S.dist, S.wt, S.wt)))
C = pd.DataFrame(C); C['rep'] = 0
NREP = 20
reps = []
for rep in range(1, NREP):
    rg = np.random.default_rng(SEED + 1000 + rep)
    Sr = pd.concat([assign(wd[wd.fold == f], wd[wd.fold != f], rg) for f in range(K)])
    Sr['dist_sim'] = np.hypot(Sr.sx - Sr.x0, Sr.sy - Sr.y0); Sr['c0'] = comuna_of(Sr.x0, Sr.y0); Sr['c_obs'] = comuna_of(Sr.x1, Sr.y1)
    Sr['c_sim'] = comuna_of(Sr.sx, Sr.sy)
    o_ = Sr.c0.astype(str) + '>' + Sr.c_obs.astype(str); ww = Sr.wt.reset_index(drop=True)
    sp_od, cpc_od = flows_metrics(o_.values, (Sr.c0.astype(str) + '>' + Sr.c_sim.astype(str)).values, ww)
    sp_g, cpc_g = flows_metrics(cell(Sr.x1, Sr.y1).values, cell(Sr.sx, Sr.sy).values, ww)
    reps.append(dict(destination_rule='model_rule', rep=rep, n_trips=len(Sr), spearman_od_comuna=sp_od, cpc_od_comuna=cpc_od, spearman_dest_1km=sp_g,
                     cpc_dest_1km=cpc_g, intra_comuna_obs=wavg(Sr.c0 == Sr.c_obs, Sr.wt), intra_comuna_sim=wavg(Sr.c0 == Sr.c_sim, Sr.wt),
                     median_dist_obs=float(np.median(Sr.dist)), median_dist_sim=float(np.median(Sr.dist_sim)),
                     w1_distance=wasserstein_distance(Sr.dist_sim, Sr.dist, Sr.wt, Sr.wt)))
allrep = pd.concat([C[C.destination_rule == 'model_rule'], pd.DataFrame(reps)], ignore_index=True)
allrep.to_csv(OUT / 'eod_cv_od_validation_replicates.csv', index=False)
num = allrep.select_dtypes('number').drop(columns=['rep'])
summ = pd.DataFrame([dict(destination_rule=f'model_rule (mean of {NREP} draws)', **num.mean().to_dict()),
                     dict(destination_rule='model_rule (min)', **num.min().to_dict()), dict(destination_rule='model_rule (max)', **num.max().to_dict())])
C = pd.concat([summ, C[C.destination_rule == 'nearest_facility']], ignore_index=True)
for p_, d in S.groupby('purpose'):
    sp, cpc = flows_metrics(cell(d.x1, d.y1).values, cell(d.sx, d.sy).values, d.wt.reset_index(drop=True))
    C = pd.concat([C, pd.DataFrame([dict(destination_rule=f'model_rule[{p_}]', n_trips=len(d), spearman_dest_1km=sp, cpc_dest_1km=cpc,
                                         median_dist_obs=float(np.median(d.dist)), median_dist_sim=float(np.median(d.dist_sim)))])], ignore_index=True)
B.to_csv(OUT / 'eod_cv_mobility_distributions.csv', index=False)
C.to_csv(OUT / 'eod_cv_od_validation.csv', index=False)
pd.set_option('display.width', 220)
txt = (f"Geographic fields in EOD Viaje: ComunaOrigen/Destino, SectorOrigen/Destino, ZonaOrigen/Destino, OrigenCoordX/Y, DestinoCoordX/Y (geocoded, PSAD56)\n"
       f"Highest common spatial resolution used: point coordinates, aggregated to municipality OD and 1-km destination cells\n\n"
       f"A participation (held-out, {len(per):,} persons): Brier {summA['brier']:.4f} vs null {summA['brier_null']:.4f} | AUC {summA['auc']:.3f} | "
       f"walk share observed {summA['obs']:.3f} predicted {summA['pred']:.3f} | by comuna: r {summA['cut_r']:.2f}, weighted MAE {summA['cut_mae_pp']:.1f} pp\n"
       + part[part.group.isin(['age_band', 'vuln_group', 'car'])].round(3).to_string(index=False) + '\n\ncalibration deciles:\n'
       + part[part.group == 'calibration_decile'].round(3).to_string(index=False) +
       f"\n\nB distributions (per fold):\n{B.round(3).to_string(index=False)}\n\nC destination geography ({len(S):,} held-out walking trips):\n{C.round(3).to_string(index=False)}")
(OUT / 'eod_cv_resumen.txt').write_text(txt, encoding='utf-8')
print(txt)
