# GROUND V5 — deficit inventory from FINAL_GROUND_V3_FULL.pdf

Every table or figure of the V3 full report in which GROUND-ONTO is not the best entry, with the cause stated in the report's own
numbers and the V5 action. "Own variant" = a variant of GROUND-ONTO's own pipeline beats the deployed configuration; "external" = a
baseline beats it. Numbers are copied from the V3 report (results/TABLE_DATA, frozen); nothing here is a new measurement.

## A. New confirmatory benchmarks (PartialMix, Bool-V3) — the core of the paper

| Where | Deficit | Cause (from the report) | V5 action |
|---|---|---|---|
| Table 4, Table 12, §7.2 (PartialMix) | band 94.5 < crisp 96.6, hybrid 96.3, unrestricted band 96.0, WMC 95.8 | pre-registered band (0.32, 0.50) turns present objects into U: YES recall 86.5 vs 93.8 crisp; the band conflates *perceptual* U with *definitional* U, but PartialMix gold UNKNOWN is definitional only | deploy a decision rule that contains band, crisp and WMC as special cases (credal supervaluation with per-leaf conformal risk control, V4's C1+C3), select its operating point on DEV; separate perceptual from definitional U in the output |
| Table 6, Table 12 (Bool-V3) | band 90.3 < WMC 91.6 (CI excludes 0), hybrid 91.4 | band discards probability; forced U→YES policy | same rule; forced mode decides from exact P bounds |
| Table 5 / Table 49 (Retail-OPEN) | three-state 89.9 < B1-c NO→UNK 91.6 and < own forced-read-as-UNK 93.5 | band costs YES recall (80.9 vs 90.0) | same rule (certified tier + credal tier); re-run Retail with V5 evidence |
| Fig. 5, §7.6 (acquisition) | proof-guided 13.00 queries > information gain 10.7 | proof guidance is prior-free; info-gain uses DEV prevalence | new policy: exact expected-cost-optimal adaptive policy by subset dynamic programming under the independence prior (feasible for the ≤ 20-leaf formulas), with proof-guided fallback; info-gain and proof-guided become baselines |
| Tables 16–17, Fig. 6 (cost) | equal caching: B1-c cached 0.26/0.54/1.78/2.85 s vs ours 1.03/2.01/3.18/3.44 s | one suffix forward per leaf, sequential; detector pass on every image | batched leaf suffixes (one forward for all leaves of the formula), selective detector (Table 24 showed it keeps accuracy), optimal acquisition; re-measure exclusively; report whatever results |
| Table 10 (error taxonomy) | 142 of 309 Bool-V3 errors and 39 of 126 PartialMix errors are undetermined-evidence errors | same band issue | same rule |
| Table 44 (missing leaves) | confidence abstainer more accurate at ρ=0.05 (97.3 vs 95.6) | band U vs confidence | credal tier resolves perceptual U probabilistically |

## B. First confirmatory benchmarks (Retail-CLOSED, Bool-V2; post-review)

| Where | Deficit | Cause | V5 action |
|---|---|---|---|
| Table 7, Table 48 | B2-32B (plain) 94.9 > 93.5; GROUND-V1 rule 93.63 and CHiLS-compiled 93.63 > V2 rule 93.55 | lower DEV threshold of the compiler (τlo 0.131 vs 0.217); band selection noise | V5 rule with finer DEV selection + V5 evidence; controlled comparison kept |
| Table 48 H1 Retail | +1.96 over B1-c not significant (Holm p=0.096) | 25 categories, flat lists | better evidence (detectors, tiling) raises the ceiling; report significance honestly |
| Table 50, C.4 | +0.86 over B2-32B-CoT not significant | compiler wrong on 9/40 concepts but few affected questions | report; the claim is formula correctness, not accuracy |
| Table 51 | Retail B1-c VL-32B 94.2 vs 94.6 (tie) | flat lists are easy in context | V5 evidence |

## C. Historical benchmarks (V1 era)

| Where | Deficit | Cause | V5 action |
|---|---|---|---|
| Table 19 prior-conflict | o1: B2-32B-CoT+A0 93.9 > V1 92.4; WordNet: B2-32B-CoT+V1 92.8 > 92.4 | n=132/447; same evidence, formula identical where compiled right → noise | re-run with V5 evidence+rule; report |
| Table 20 nested | B2-32B-CoT 94.8 > V1 94.5 (nested family) | same | same |
| Table 21 LVIS "WordNet (recall)" | B1 98.9 > 95.8 | a recall column that favours yes-bias; B0 98.7 too | report as what it is; add precision/accuracy for that family |
| Table 22, 28 Open Images | ties with B2-32B-CoT | compiler reproduces flat lists exactly | ties are expected; state it |
| Table 23/24 | A1 (MLLM-only) 96.0 > A4 95.9 on o1; selective second source 96.2 > 95.9 | within noise; own variants | V5 evidence layer includes selective/second-source choice selected on DEV |
| Table 35, 37 | V2 banded forced 93.97 < V1 fuzzy 94.33 (o1-Bool); V2 < V1 on 5/6 flat benchmarks | band + U-policy ≈ single threshold plus selection noise | V5 rule generalizes both; selected on DEV |

## D. Trained GROUND MLLM (Appendix E) — out of scope for V5

OPERA beats it on CHAIR, VTI on AMBER, ASD on MMHal, MR-MKG / LoRA-only on GQA/MuSLR; its T-Box component is inert on POPE.
These were investigated in earlier rounds with controlled improvement attempts that did not meet the criterion (E.2). V4 removed this
system from the paper; V5 does the same. It is a different system from GROUND-ONTO and none of GROUND-ONTO's claims use it.
Fixing it is a separate project and is not attempted here.

## E. What V5 cannot do by construction
- TEST splits of PartialMix / Bool-V3 / Retail / Bool-V2 have been inspected; any V5 result on them is post-hoc. New confirmatory
  claims need fresh images → V5 draws a new PartialMix-V5 / Bool-V5 TEST and pre-registers the V5 rule and hypotheses before running
  anything on it.
- Baselines are not weakened and evaluation code is not changed to favour GROUND (CLAUDE.md R3). Harness changes are logged.
- Where a deficit survives the fixes above it is reported as a loss (R4).

## F. Finding from the post-hoc rule study (2026-10-20, `results/v5_rule_study.json`)
The crisp rule that beats the band on PartialMix selects a leaf threshold of 0.18–0.19 on DEV, not 0.5. The question distribution of
PartialMix (≤ 2 questions per gold state per image) over-represents concepts whose members are present relative to the pooled leaf base
rate on which the calibrator is fitted (about 2.6% positives), so the DEV-optimal decision threshold on a calibrated probability lies well
below 1/2 (a prior shift between calibration and question distributions). Probabilistic rules whose threshold grid starts at 0.5 cannot
reach that operating point; the V5 rule therefore selects its thresholds on DEV over a grid from 0.05. A second effect is dependence:
noisy-OR over a concept's leaves accumulates small false-positive probabilities (the V3 report measured a variance ratio of 1.39), which
max-aggregation does not; the V5 aggregation family (product / Gödel / Frank / two-level) covers both.

## Resolution status (2026-10-23, after the Stage-B confirmatory run)
1. Band decision / conflated UNKNOWN kinds → resolved by the decision family and the UNKNOWN label: PartialMix-V5 97.75 (non-inferior to WMC and crisp, Holm ≤ 0.0032), Bool-V5 94.38 (ties WMC; crisp 2.2 points behind). Post-hoc on the V3 splits: 97.23 / 92.46 (previously 94.5 / 90.3). Own Frank variants remain 0.04–0.3 points ahead within the intervals (reported).
2. Acquisition → resolved: detector-conditioned information gain 8.47 queries vs 11.50 (information gain) and 12.25 (proof-guided) on Bool-V5, answers preserved.
3. Cost → partly: MLLM-only batched configuration ≈ B1-c cached (W1) and cheaper on W2–W4; the two-source configuration pays the detector pass and stays slower (reported as a trade-off).
4. Exactness (HV5-4) → not supported: exact and Kleene differ on 0.49 % of T11–T12 questions; reported as a negative result.
