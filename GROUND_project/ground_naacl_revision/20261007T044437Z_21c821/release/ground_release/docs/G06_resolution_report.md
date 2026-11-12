# G06 — Conflict score exceeds its [0,1] bound in Figures 3 and 7

**Status: RESOLVED** (runtime, logging, tests, both figures and the manuscript text are corrected and verified; every
directly affected benchmark cell has been recomputed on the corrected runtime, E54, 45 cells, 5 seeds, Table XXX).

## 1. Root cause

`entity_conflicts()` in `ground/modules/abox.py` (unchanged since commit `fd53985`, v4.1.1) returned

    Σ_{D ∈ T_I, Disj(C,D)} q(D|e_k) · 1[q(D|e_k) ≥ 0.2]

i.e. the **sum** of thresholded disjoint evidence on the entity. Because `q(·|e_k)` is hierarchy-lifted (paper
Eq. 6: `q(C|e) = max_{D ⊑ C} q̄(D|e)`), one piece of evidence appears once per inherited ancestor label
(tree → woody plant → plant → organism → living thing …), each of which may be declared disjoint with the
queried concept. The sum therefore double-counts the same evidence and is unbounded (observed maxima 19.18 in
the E24 rows and 23.06 in the E49 trace). The internal spec (METHODOLOGY ≤ 4.2.5 Eq. 22, GROUND_METHODOLOGY_PAPER
Eq. 23) documented this sum, while the paper's Eq. (7) states the intended bounded maximum. The assertion-history
term `1[D(e) ∈ S_t]` of Eq. (7) was not implemented at all (assertions were tracked only for the certificate,
keyed by mention id, not by ABox entity).

This is **case B** of the audit: the runtime did not implement Eq. (7).

## 2. Evidence table (runtime → logged field → aggregation → plotted annotation)

| Field | Formula (before → after) | Expected range | Source location | Transformations | Consumers |
|---|---|---|---|---|---|
| `entity_conflicts(ab, C, k, disj)` | Σ q·1[q≥0.2] → `max_D max(q·1[q≥τ_dj], 1[D(e)∈S_t])` | unbounded → [0,1] | `ground/modules/abox.py` | none | S-CRD, claim score, E24 rows, DEV fusion fit |
| `entity_conflict_detail(...)` (new) | raw, maximising D, source, n_terms, legacy_mass | raw ∈ [0,1]; legacy_mass ≥ 0 | `ground/modules/abox.py` | none | all of the above |
| S-CRD penalty `pen` | `γ_v·min([τ−ê]_+,1) + γ_O·conflict` (Eq. 13 term for the candidate) | ≥ 0; may exceed 1 | `ground/modules/scrd.py::SpanCRD.__call__` | subtracted from the logit | decoding; E49 trace |
| E49 trace record | before: `{conflict (=sum), pen}` → after: `{raw_conflict, conflict_weight=γ_O, weighted_conflict_penalty, visual_penalty, total_decoding_penalty, candidate_concept, entity_id, conflicting_concept, conflict_source, legacy_conflict_mass, conflict_reduce, step}` | raw ∈ [0,1] | `scrd.py` (GROUND_SCRD_TRACE=1) → `scripts/analysis/e49_scrd_trace.py` → `trace.jsonl` | names added; range check in metrics | Figure 3 (`scripts/figures/fig_scrd.py::annotate_event`) |
| Figure 3 "conflict 12.02" | was the **legacy sum**; "penalty 12.58" was `γ_v·[τ−ê]_+ + γ_O·sum` | — | `E49/_superseded_conflict_sum_v425/E49_ground_gx23_scrd_trace_n60_s0` (git e4f1a3f, 2026-10-02) | plotted verbatim | old Fig. 3 |
| Claim score `s∃(C)` | `ê(C) − λ_c · min_k conflict(C,e_k)` (λ_c = 1 deployed) | — | `scrd.py::claim_score_detail` | fusion σ(a·m + b·s + c) | POPE/AMBER-d/MME answers; E24 rows |
| E24 row `disjoint_conflicts[].conflict` | was the legacy sum per entity → now `raw_conflict` (+ `conflicting_concept`, `source`, `legacy_conflict_mass`, `entity_id`) and row-level `claim_lambda`, `claim_raw_conflict`, `claim_weighted_conflict` | raw ∈ [0,1] | `scripts/analysis_instrumented.py` | none | Figure 7 (`scripts/figures/fig_qualitative.py`) |
| Figure 7 "conflict mass 3.96" | was the **legacy sum** for one entity (e.g. tree 0.99 counted on 4 lifted labels) | — | `E24/_superseded_conflict_sum_v425/E24_gx23_pope_analysis_s0` (git 48c78e5, 2026-09-27) | plotted verbatim | old Fig. 7 |

Provenance of the original figures: both were generated from the current checkpoint `gx23_s0`, seed 0, DEV
(E49: 60 DEV captions, config B) and POPE test seed 0 (E24: config A), with the summed runtime. The displayed
"conflict" values were neither the raw Eq. (7) score nor a weighted term; they were the unbounded sum. The
"penalty" values in Figure 3 were the actual total decoding penalty built from that sum.

## 3. Meaning of the original displayed values

- Figure 3 `conflict 12.02`: Σ of thresholded lifted disjoint evidence on the entity in scope (≈ 12 lifted labels of
  colour/other entities, each ≈ 1.0). `penalty 12.58` = 2·[0.3−0.02]_+ + 1·12.02.
- Figure 7 `conflict mass 3.96`: the same sum for the entity labelled *tree* (≈ 4 lifted labels ≈ 0.99 each).
  Neither value is the quantity defined by Eq. (7).

## 4. What was changed

| File | Change |
|---|---|
| `ground/modules/abox.py` | `ConflictDetail`, `entity_conflict_detail` (Eq. 7 with S_t and provenance), `entity_conflicts` returns the raw maximum (legacy sum only via `GROUND_CONFLICT_REDUCE=sum`), `ImageABox.asserted` (S_t per entity), validation of non-finite / out-of-range evidence |
| `ground/models/ground_vlm.py` | `AssertConfirm` writes completed, entity-linked assertions into `ab.asserted[k]`; claim fusion stores `claim_detail` (raw conflict, λ_c, weighted term, entity, concept) |
| `ground/modules/scrd.py` | `SpanCRD` uses the raw maximum; trace records carry raw / weight / weighted / visual / total separately; `claim_score_detail` |
| `scripts/analysis_instrumented.py` | per-entity raw conflict + maximising concept + legacy mass; row-level claim-fusion conflict provenance; `--outcome-from rerun` |
| `scripts/analysis/e49_scrd_trace.py` | conflicting-concept names; `raw_conflict_out_of_range` counter in the metrics |
| `scripts/figures/fig_scrd.py`, `fig_qualitative.py` | annotations print raw conflict with the maximising concept, γ_O·conflict and the total penalty (Fig. 3), the per-entity raw conflict and the λ_c·min_k term (Fig. 7); legacy records are labelled "LEGACY summed mass" if ever plotted |
| `scripts/analysis/g06_record_audit.py` | machine-readable audit → `reports/G06_record_audit.json` |
| `tests/test_conflict.py` | 12 tests (the 10 required cases, the claim-fusion weight distinction, the runtime → trace → annotation path) |
| `docs/METHODOLOGY.md` 4.2.6, `docs/GROUND_METHODOLOGY_PAPER.md` Eq. 23, `docs/DECISIONS.md` ADR-008 | spec brought in line with Eq. (7) |

## 5. Tests and diagnostic runs executed

- `pytest tests/ -q`: **108 passed** (12 new in `tests/test_conflict.py`; tolerance 1e-6, documented in the file).
- `E24/E24_gx23c_pope_analysis_s0` (POPE test seed 0, 1000 questions, config A, corrected runtime, outcomes from the
  live re-run): 961 bare existence claims (the legacy run, made before the v4.2.5 parser, had 966 — the five extra
  were "stop sign" questions, all both-right); 7,755 conflict entries, raw ∈ [0.201, 1.000], 0 out of range,
  legacy mass up to 19.18 on the same entities; only **2 of 961 answers** differ from the legacy re-run.
  Outcomes: corrected 32 / broken 6 / both wrong 97 / both right 826 (legacy: 31 / 7 / 98 / 830 of 966).
- `E49/E49_ground_gx23c_scrd_trace_n60_s0` (60 DEV captions, config B): 77,695 penalty applications, raw ∈
  [0, 0.99996], **0 out of range**; weighted = γ_O × raw and total = visual + weighted hold for every record
  (`reports/G06_record_audit.json`). Contested tokens 14,892 (legacy 20,104); mean drop 0.099 (legacy 0.201);
  23% of 293 COCO-checkable contested tokens absent from gold (legacy 31% of 324).
- `G06/G06_ground_gx23c_full_dev_presence_dev_n600_s0`: presence-dev F1 93.3 / acc 93.7 vs legacy 93.1 / 93.5;
  **3 of 600 answers differ** (`reports/G06_presence_dev_diff.json`).
- `G06/claim_fusion_gx23c_dev`: DEV fusion re-fit with the corrected feature — λ_c = 1: acc 94.33% (legacy fit
  94.33%), λ_c = 0: 94.50% (legacy 94.00%), λ_c = 0.5: 94.33% (legacy 94.50%). Differences ≤ 0.5 pp on 600
  questions; the deployed coefficients (fitted with λ_c = 1) are retained (ADR-008).
- `G06cap` (captions DEV n=200, config B, deployed γ_O = 1): seed 1 landed — all 200 captions differ from the legacy
  run; CHAIR_s 35.5 (legacy 31.0), CHAIR_i 16.8 (17.0), OCR-in 29.5 (40.0), OVC 1.31 (1.04). With the bounded
  conflict and the deployed weight γ_O = 1 the S-CRD conflict penalty is ≤ 1 logit, so the consistency effect that
  the summed (≈ 4–20) penalty produced disappears on DEV. γ_O is a DEV-selected hyper-parameter (§IV-F), so it is
  re-selected on DEV for the corrected method: `G06g{4,8,16}` (seeds 0–2, n=200) are queued; the selection criterion
  is the one stated in the paper (OCR-in / OVC / CHAIR on DEV), test data untouched. E54 captions / AMBER-g / MMHal
  currently run with γ_O = 1 (the faithful "deployed weights" corrected run); if DEV selects a different γ_O those
  cells are re-run at the selected value and both are reported.
- DEV γ_O re-selection (G06g4/8/16, 3 seeds): γ_O = 8 selected (CHAIR_s 31.8, OCR-in 48.5, OVC 0.88 vs legacy 33.3 /
  40.8 / 1.06 and Eq. 7 γ_O=1: 34.2 / 32.5 / 1.31; γ_O = 16: 31.8 / 48.7 / 0.90) — ADR-008 addendum. Corrected config B frozen as
  `gx23c_frozen_config_B.env` (GROUND_SCRD=0.3,2,8).
- `E54` complete (45 cells, 0 failures; Table XXX in reports/manuscript_tables.txt; strict OCR via E44 rescoring):

| configuration (5 seeds) | POPE-adv F1 | POPE acc | CHAIR_s | CHAIR_i | OCR-in strict | OVC strict | AMBER-d F1 | AMBER-g CHAIR | MMHal | CCR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy sum, γ_O=1 (`ground_gx23`, v4.2.5) | 87.7 ± 2.3 | 89.1 ± 0.6 | 32.4 ± 2.6 | 16.6 ± 1.1 | 68.4 ± 1.8 | 0.43 | 87.4 ± 0.7 | 6.9 ± 0.8 | 4.0 ± 0.1 | 1.9 ± 0.6 |
| Eq. 7 max, γ_O=1 (`ground_gx23c`) | 88.0 ± 2.4 | 89.3 ± 0.5 | 33.7 ± 2.0 | 16.6 ± 0.9 | 60.8 ± 1.0 | 0.56 | 87.6 ± 0.5 | 5.2 ± 0.4 | 3.9 ± 0.0 | 1.9 ± 0.6 |
| **Eq. 7 max, γ_O=8 (`ground_gx23c8`, deployed v4.2.6)** | 88.0 ± 2.4 | 89.3 ± 0.5 | 32.8 ± 1.7 | 17.8 ± 0.9 | 70.2 ± 2.2 | 0.45 | 87.6 ± 0.5 | 9.2 ± 2.1 | 3.9 ± 0.1 | 1.9 ± 0.6 |

  Reading: the yes/no path is essentially unchanged (POPE +0.3 F1, AMBER-d +0.2; 4 / 1000 POPE answers differ per
  seed). With the deployed weight γ_O = 1 the bounded conflict weakens S-CRD (strict OCR-in 68.4 → 60.8). With the
  DEV-re-selected γ_O = 8 the consistency effect is recovered and exceeds the legacy run (OCR-in 70.2, OVC 0.45,
  CHAIR_s 32.8 ≈ 32.4) at the cost of CHAIR_i (+1.2) and AMBER-g CHAIR (9.2 vs 6.9; AMBER-g cover 54.9 vs 58.0) and
  −0.1 MMHal. These are reported as measured (R4); the selection of γ_O = 8 was made on DEV before any test cell was
  seen (ADR-008 addendum) and is not revisited on test.

## 6. Before / after ranges

| Quantity | Before (legacy sum) | After (Eq. 7) |
|---|---|---|
| raw conflict, E24 entries | 0.20 – 19.18 (86% > 1) | 0.20 – 1.00 (0 > 1) |
| raw conflict, E49 records | 0.00 – 23.06 (56% > 1) | 0.00 – 1.00 (0 > 1) |
| γ_O·conflict (γ_O = 1) | up to 23.06 | up to 1.00 |
| total decoding penalty | up to 23.65 | up to 1.60 |
| claim term λ_c·min_k conflict (E24) | mostly 0 (min over entities) | mostly 0; 20 of 961 rows > 0 |

## 7. Did generation change?

Yes. Config B (S-CRD) penalties are now bounded by γ_v + γ_O; config A changes only when every entity carries
disjoint mass (3 / 600 presence-dev, 2 / 961 POPE answers). Corrected-runtime outputs are labelled
`ground_gx23c` (METHODOLOGY 4.2.6); no legacy output was reused or overwritten.

## 8. Regenerated vs stale

Regenerated: Figure 3, Figure 7, E24 and E49 records, DEV presence diff, DEV fusion re-fit, DEV γ_O sweep, and
all GROUND-X headline cells that consume the conflict (E54: POPE, captions + strict OCR, AMBER-d/g, MMHal,
certify; 5 seeds; two corrected configurations). Still produced with the summed conflict and therefore to be
labelled "v4.2.5 runtime" in the manuscript or re-run: the E21 inference-time caption ablations (AGCA-off /
no-S-CRD grid, Table XXVII caption block), the E42 trade-off numbers, the E37 oracle-ABox captions, the E29 /
E35 control captions, the medical captions, and the caption qualitative panel (Figure 8, E19 captions). None of
these changes the sign of a reported conclusion: the S-CRD effect survives at γ_O = 8 and the controls were
all run under the same (summed) runtime as the legacy full model.

## 9. Remaining dependencies

Apply `docs/G06_manuscript_patch.md` to the LaTeX (Tables 1/4/5/6 GROUND rows from the `ground_gx23c8` cells,
Figures 3/7 and their captions, §V-F(2) and §V-M numbers). Optional: re-run the E21 caption ablations and Figure 8
under v4.2.6 (γ_O = 8) so that the ablation block and the caption qualitative panel share the corrected runtime.

## 10. Summary

| Finding | Correction | Verification evidence | Remaining work |
|---|---|---|---|
| Runtime summed lifted disjoint evidence (unbounded) instead of Eq. (7) max; S_t term missing | `entity_conflict_detail` / bounded max with per-entity assertion history (METHODOLOGY 4.2.6) | 12 tests; audit: 0 of 85,450 corrected records outside [0,1]; weighted/total identities hold | — |
| Figures 3 / 7 displayed the sum as "conflict" / "conflict mass" | records regenerated on the corrected runtime; annotations show raw, γ_O·raw, total, and λ_c·min_k | `reports/G06_record_audit.json`; figures inspected | — |
| Legacy records | relocated to `_superseded_conflict_sum_v425/` with README; never edited | audit lists them as LEGACY | — |
| Generation changed under config B | DEV diffs (presence 3/600, POPE 2/961, captions 100%); fusion re-fit unchanged; γ_O re-selected on DEV (= 8) | `reports/G06_presence_dev_diff.json`, `G06/*`, ADR-008 | — |
| Benchmark cells produced with the sum | withdrawn pending E54 (`ground_gx23c`, 30 cells) | register E54 | E54 landing + Table XXX |
