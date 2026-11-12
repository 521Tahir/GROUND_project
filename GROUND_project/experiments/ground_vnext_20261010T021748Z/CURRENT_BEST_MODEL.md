# CURRENT_BEST_MODEL (2026-10-10, interim — not frozen)

No configuration is frozen as GROUND-vNext: no ontology-specific mechanism passed its control (NOVELTY_AUDIT.md).
Strongest verified per-path components (each traceable to 5-seed runs unless noted):
- Yes/no claims (POPE, AMBER-d): released config A (`ground_gx23s`, claim fusion). POPE-R 91.1, POPE-P 89.5, POPE-A 88.3 — best same-backbone; AMBER-d 87.1 (VTI 88.5 leads).
- Short-answer / multiple-choice reasoning: GROUND-TL via prompt-form routing (Cursor campaign; DEV-accepted, RTCONFIRM 5 seeds): wins MMMU 54.3 and MuSLR 67.0; −0.02 to −1.0 pp behind the best baseline on GQA, ScienceQA-IMG, OK-VQA, A-OKVQA.
- Captions: released config B + self-verification mention deletion (Cursor, locked cutoff −4, val2014 test running). DEV: CHAIR_s 36.7→27.0. A stricter DEV-only cutoff 0 gives 19.0 / 11.1 / recall −2.5 pp, but exceeds the Cursor campaign's pre-registered 10% object-drop cap (user decision).

## 2026-10-10 update — GROUND-ONTO (controllable grounding under a user ontology): CONFIRMED, 5 seeds x 2 independent ontologies
Definition: paper_final/GROUND_ONTO_SECTION.tex (Eqs. leaves / leaf score / decision). Code: code/GROUND_project/scripts/vnext/oc_leafscores_fast.py (+ oc_analyse.py).
Frozen settings: checkpoints gx23_s0-4, lens region_router_v23, fusion coefficients of released config A (0.7005, 0.8221, 1.1399), max-aggregation, DEV-fitted threshold.
TEST (300 untouched images): ontology 1 accuracy 95.0±0.0 (best baseline 87.3), prior-conflict 93.2 (best baseline 63.6); ontology 2 92.6±0.2 (best 85.5), conflict 79.6±0.6 (best 32.3).
Standard taxonomy (control): tie with the backbone given definitions (95.4 vs 94.0-95.1). POPE/CHAIR/AMBER are unchanged by this mechanism.
