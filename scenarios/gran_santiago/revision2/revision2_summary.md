# Revision round 2: summary

8 October 2026. Specification: `TESIS/DATOS/CEUS_revision_round2_for_Claude_Code.md`. Protocol (fixed before evaluation): `protocolo_revision2.md`. All new analyses are sensitivity or validation analyses and are labelled as such.

## 1. Equal-resource budget (R2.1)

**Implementation**
- Cost per segment: C_e = L_e · max(0, 0.5 − s_e), in canopy-deficit km.
- Total eligible deficit: 6,668 km.
- Budgets: 0.75%, 1.5% and 3.0% (50, 100 and 200 km). These fractions were fixed for scale comparability with 100/200/400 km before any outcome was seen.
- Selection: each rule keeps its ranking and its prefix is cut at the budget. All 17 rules were re-evaluated on the test days with 3 seeds (1,377 runs).
- Check: the re-implemented zone orderings reproduce the original selections exactly.

**Results (3%)**

| Rule | Street km treated | Burden averted |
|---|---|---|
| Walking flow | 412 | 9.48% |
| Full exposure | 411 | 9.43% |
| Hybrid λ=3 | 412 | 8.53% |
| Best street-level residential | 408 | 2.40% |
| Zone vulnerability–greenness index | 431 | 1.76% |
| Zone vulnerability | 439 | 1.63% |
| Random | 458 | 1.45% |

Flow / best rival = 3.95, against 3.95 under the street-length budget.

**Effect on the central claim:** unchanged. Even under the length budget, rules treated similar amounts of canopy deficit (175–200 km at 400 km), because every rule multiplies its priority by the canopy deficit.

## 2. Alternative disparity measure (R2.2)

**Definition:** D_HL = burden per older adult in high-vulnerability blocks ÷ the same in low-vulnerability blocks (terciles). Value before planting: 1.23.

**Results at 400 km (length budget)**

| Rule | D_HL | Municipal ratio | Averted among high-vulnerability older adults |
|---|---|---|---|
| Hybrid λ=3 | 1.10 | 1.20 | 12.9% |
| Flow | 1.20 | 1.33 | 9.7% |
| Zone vulnerability–greenness index | 1.19 | 1.30 | 3.3% |
| Zone vulnerability | 1.20 | 1.34 | 3.0% |

The equal-resource budget gives the same pattern.

**Is hybrid dominance robust?** Yes. Under both disparity measures, the hybrid rule averts more exposure and leaves less disparity than the static rules. Flow alone matches static rules on D_HL while averting about 5× more exposure.

## 3. EOD validation (R2.3)

**What can be validated:** the EOD Viaje table has ComunaOrigen/Destino, SectorOrigen/Destino, ZonaOrigen/Destino and geocoded origin and destination coordinates. Highest resolution used: points, aggregated to municipality OD and to 1-km destination cells.

**Design**
- 5-fold cross-validation by household (seed 2026), with expansion weights.
- Validation mode: held-out survey respondents, not the 2024 population.
- 5,723 persons aged 60+; 786 held-out walking trips with valid O/D within 3 km.

**Results**
- **Participation**
  - Well calibrated in aggregate: 28.7% predicted vs 28.7% observed; ≤ 0.2 pp error by age, vulnerability and car.
  - Calibration by decile is reasonable, with over-prediction in the 9th decile.
  - Weak individual discrimination: AUC 0.57; Brier 0.203 vs 0.205 for a constant.
  - Municipal shares reproduced only moderately (r = 0.43, MAE 5.9 pp).
- **Distributions**
  - Purpose: TVD 0.04.
  - Departure hour: TVD 0.31 vs 0.30 expected from sampling noise alone. A first run had a date-parsing error (HoraIni read as a number); it was corrected.
  - Distance targets: W1 ≈ 55 m.
- **Destination geography** (model rule; mean of 20 draws, range in brackets)
  - Distances reproduced: median 573 m vs 559 m observed. The nearest-facility rule would give 133 m.
  - Municipal OD: CPC 0.88 [0.87–0.90], Spearman 0.53.
  - Within-municipality trips: 84% vs 89% observed.
  - 1-km destination cells: only moderate, CPC 0.61 [0.59–0.63] and Spearman 0.33, about the same as the nearest-facility reference (0.63 / 0.35).
  - By purpose: weakest for social/recreation, which the model sends to green spaces, and for health, where samples are small.

**What remains unvalidated:** street routes, and the exact location of destinations. Brief branch D applies: exact street rankings should be treated cautiously. The structural sensitivity (Mroute/Mdest) shows that the broad conclusion holds.

## 4. Route uncertainty (R2.6)

- σ = 0.3, not 0.32. It is **heuristic**, set in round 1 without calibration or a literature source.
- Detour ratio (perturbed ÷ shortest): median +2.3%, p90 +9.6%, p99 +23%. 19% of pairs keep the same route.
- Modest detours. A further σ sweep was not necessary for the claim and was not run.

## 5. Claim audit

| Claim | Label | Justification |
|---|---|---|
| Mobility-based targeting averts several times more exposure than static residential targeting | SUPPORTED AS WRITTEN | ~4× the best street-level residential rule under every condition, both budget types and both disparity metrics |
| Flow ≈ full exposure (heat detail adds little to street choice) | SUPPORTED, wording softened | Holds in all 12 conditions and under the equal-resource budget. Now "near-sufficient", with "flow + canopy deficit" stated explicitly |
| The heat field changes disparity more than location | SUPPORTED AS WRITTEN | Municipal ratio 1.31–1.87 across fields; selections overlap 84–92% |
| Hybrid rule dominates static targeting on both objectives | SUPPORTED AS WRITTEN | Holds for the municipal ratio, D_HL and the equal-resource budget. λ=3 is stated as illustrative |
| Mobility generator credibility | SUPPORTED BUT SOFTENED | Participation and distributions calibrated; destination geography reproduced only at municipal and distance scale |
| Mis-specified mobility still beats static targeting | SUPPORTED AS WRITTEN | Mroute: 7.0% vs 2.4%; Mdest: 9.1% vs 2.3% |
| Elevation vs LST for air temperature | SUPPORTED AS WRITTEN (Santiago-specific wording) | Unchanged |
| Health plausibility; no spatial power | SUPPORTED AS WRITTEN | Unchanged; detail moved to the Supplement |
| "Minimal sufficient rule" | NOT SUPPORTED AS PHRASED → replaced | Now "a simpler mobility-based rule captured nearly all of the decision benefit" |
| "13 robustness conditions" | NOT SUPPORTED → corrected | The registry gives 12 (principal + 11) |

## 6. Manuscript edits made

- **§2:** new paragraph "Model complexity and decision value", citing Lee 1973 and Sun et al. 2016 (verified).
- **§5:** shortened. New §5.2 "Mobility generator" (validation ladder). Health methods condensed; detail moved to S4/S6.
- **§6:**
  - zone index renamed "vulnerability–greenness index", with a note that it has no thermal term;
  - λ=3 stated as illustrative;
  - equal-resource budget and D_HL added to §6.3.
- **§7:**
  - mobility-generator results paragraph in §7.1;
  - equal-resource result in §7.4;
  - D_HL in §7.5.
- **§8:**
  - "near-sufficient";
  - flow + canopy deficit;
  - the EMS 2024 microdata are stated as not public;
  - mobility validation summarised in the limitations.
- **Abstract and Conclusions:** canopy deficit made explicit; "nearly all of the decision benefit".
- **Figure:** the condition count is generated from the registry.
- **Supplement:** S6 completed (moved methods + power); S9 detour diagnostic; new S10 (EOD validation tables) and S11 (budget and D_HL tables).

## 7. Outputs

`canopy_budget_sensitivity.csv`, `distribution_metric_sensitivity.csv`, `eod_cv_participation.csv`, `eod_cv_mobility_distributions.csv`, `eod_cv_od_validation.csv` (+ `_replicates.csv`), `robustness_registry.csv`, `route_detour_diagnostics.csv`, `r2_resultados.txt`, `eod_cv_resumen.txt`.
