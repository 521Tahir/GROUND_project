# CHAIR inconsistency audit (G09) — compact report

**Status: RESOLVED.** Audit script `chair_audit/chair_audit.py`; evidence `chair_audit/chair_audit.json`,
`chair_audit/chair_audit.md`. No caption was regenerated and no evaluator setting was changed.

## Root cause
Table 1's "24.4 ± 2.8" and Table 7's "24.4 ± 2.5" do not correspond to any saved GROUND caption run. A search of
every caption run in the results store (all methods, all seeds, including superseded folders) finds **no GROUND run
with CHAIR_s between 23.5 and 25.5**; the only runs in that window are SPIN and mPLUG-Owl3 seeds. Both values are
hand-carried numbers from an earlier draft (already flagged in `docs/PAPER_RECONCILIATION.md` as "legacy/
hand-carried"), with two different standard deviations because they were carried from two different drafts. The
§V-N1 transition counts (58 / 59 / 100 / 283) are genuine: they are exactly seed 0 of the current five-seed runs
(`E03_qwen2_5_vl_7b_captions_n500_s0` vs `E19_ground_gx23_captions_n500_s0`). So the diagnostic and the tables refer
to the same experiment; only the table cells were stale.

## Provenance of the current runs
- Checkpoints `gx23_s{0..4}` (Stage 2, 5 seeds); backbone Qwen2.5-VL-7B, same 500 COCO val2014 images per seed
  (`load_chair_annotations(seed)`), same prompt "Please describe this image in detail.", `max_new_tokens=256`,
  greedy; CHAIR scorer `ground/eval/chair.py` (COCO synonym table; gold = instances_val2014 object set saved with each
  prediction). Pairing: image-id lists identical and in the same order for every seed; gold sets identical; 500 unique
  ids, 0 duplicates, 0 missing. Stored metrics equal the recomputation for all 20 runs.
- Three GROUND caption configurations exist (all five seeds each): `ground_gx23` (v4.2.5, summed conflict — the runs
  behind §V-N1 and the pre-G06 tables), `ground_gx23c` (Eq. 7 conflict, γ_O = 1) and `ground_gx23c8` (Eq. 7 conflict,
  γ_O = 8, the deployed v4.2.6/4.2.7 configuration). The manuscript must use one consistently; the deployed one is
  `ground_gx23c8` (G06 patch item 7).

## Five-seed CHAIR_s (recomputed from the saved captions, frozen scorer)
| seed | backbone | ground_gx23 (legacy) | ground_gx23c8 (deployed) |
|---|---:|---:|---:|
| 0 | 31.6 | 31.8 | 30.0 |
| 1 | 33.2 | 30.8 | 33.6 |
| 2 | 35.4 | 35.6 | 34.6 |
| 3 | 31.0 | 29.2 | 32.8 |
| 4 | 35.6 | 34.4 | 32.8 |
| **mean ± SD (ddof=1)** | **33.4 ± 2.1** | **32.4 ± 2.6** | **32.8 ± 1.7** |
| CHAIR_i mean ± SD | 16.8 ± 0.7 | 16.6 ± 1.1 | 17.8 ± 0.9 |

(`ground_gx23c`, γ_O = 1: 33.7 ± 2.0 / 16.6 ± 0.9.)

## Transition counts (seed 0, 500 images; sum and marginals verified)
| pair | corrected | introduced | both | neither | sum | backbone CHAIR_s from marginal | GROUND CHAIR_s from marginal |
|---|---:|---:|---:|---:|---:|---:|---:|
| backbone → ground_gx23 (legacy; the published §V-N1 counts) | 58 | 59 | 100 | 283 | 500 | (58+100)/500 = 31.6 ✓ | (59+100)/500 = 31.8 ✓ |
| backbone → ground_gx23c8 (deployed; regenerated Figure 8) | 70 | 62 | 88 | 280 | 500 | (70+88)/500 = 31.6 ✓ | (62+88)/500 = 30.0 ✓ |

Both marginals equal the recomputed seed-0 CHAIR_s exactly; all other seeds are in `chair_audit.md`.

## LaTeX patches (deployed configuration `ground_gx23c8`; replace legacy with v4.2.7 everywhere)
1. Table 1, GROUND row: `CHAIR$_s$ 24.4$\pm$2.8` → `32.8$\pm$1.7`; `CHAIR$_i$ 12.9$\pm$1.0` → `17.8$\pm$0.9`.
   (Backbone row stays 33.4 ± 2.1 / 16.8 ± 0.7.) Remove the bold on the GROUND CHAIR cells: OPERA (17.6 / 12.3 in
   the verified block; the printed 25.6 / 13.3 is also stale) and KG/Ontology-RAG (29.3 / 14.9) are lower.
2. §V-A: "GROUND reduces CHAIRs from the strongest displayed comparator value of 25.6 to 24.4 and CHAIRi from 13.3
   to 12.9" → "On open-ended captioning GROUND does not lead: CHAIR$_s$ 32.8 $\pm$ 1.7 against 33.4 $\pm$ 2.1 for the
   backbone and 17.6 for OPERA, and CHAIR$_i$ 17.8 $\pm$ 0.9 against 16.8 $\pm$ 0.7; the consistency gains are on
   OCR/OVC (Table 4)." Delete "GROUND achieves the highest reported mean on every metric in the comparison."
   Abstract/Introduction/Conclusion: "highest ... on all seven hallucination measures" → "on the four POPE/AMBER-d/
   MMHal measures; CHAIR is level with the backbone."
3. Table 6 (component controls), full-model row: `24.4$\pm$2.8` → `32.8$\pm$1.7`; w/o S-CRD row keeps its own
   measured value; w/o claim fusion row CHAIR cell `= full` (G08).
4. Table 7 (legacy ablation grid): delete the table, or relabel it "v2 random-router configuration (superseded)"; its
   `24.4$\pm$2.5` has no run behind it. Do not cite it in the text.
5. §V-G (geometry): unaffected (no CHAIR cells).
6. §V-N1: "GROUND-X removes all backbone-hallucinated objects in 58 images, introduces a hallucinated object in 59
   images, while both systems hallucinate in 100 cases and neither hallucinates in 283" → "... in 70 images,
   introduces one in 62, both hallucinate in 88 and neither in 280 (seed 0; marginals 31.6 % backbone and 30.0 %
   GROUND, the seed-0 CHAIR$_s$ values)". Replace "Table ??" with the Table 1 reference.
7. Figure 8: use the regenerated `reports/figures/paper/fig_qual_captions.pdf` (deployed run, seed 0) and update
   its caption to the counts above.

## Artefacts
- `chair_audit/chair_audit.py`, `chair_audit/chair_audit.json`, `chair_audit/chair_audit.md`
- Saved captions (unchanged): `$GROUND_RESULTS/E03/E03_qwen2_5_vl_7b_captions_n500_s{0..4}`,
  `E19/E19_ground_gx23_captions_n500_s{0..4}`, `E54/E54_ground_gx23c_captions_n500_s{0..4}`,
  `E54/E54_ground_gx23c8_captions_n500_s{0..4}` (predictions.jsonl, metrics.json, run_manifest.json; SHA-256
  prefixes of each predictions file are in chair_audit.json)
- Figure 8 regenerated: `reports/figures/paper/fig_qual_captions.pdf`

## Evaluator version
`ground/eval/chair.py` last changed 2026-09-18 (commit 01d14d9, before every run audited here); the caption harness
`ground/eval/captions.py` last changed 2026-09-30 (55663ee, a baseline-dispatch addition that does not touch scoring).
The stored metrics of all 20 runs equal a fresh recomputation with the current scorer, so no evaluator drift exists.
The OPERA caption cells carry a `*` in the rendered tables: OPERA's beam/retrospection decoding produces shorter
captions (fewer object mentions), which the paper should state next to its CHAIR values.

## Supporting checks
- 20/20 runs: stored CHAIR_s/CHAIR_i == frozen-scorer recomputation (exact).
- 15/15 backbone↔GROUND pairs: identical id order, identical gold sets, 500 unique ids, sum of transitions = 500,
  marginals reproduce both CHAIR_s values exactly.
- No GROUND run with CHAIR_s near 24.4 exists (store-wide search incl. superseded folders).
