# GROUND V5 — plan

Goal set by the author: GROUND-ONTO should be the best entry in every results table and figure of the paper, with novelty as the first
priority. Constraints that override the goal (CLAUDE.md R1–R4, memory rules): no number without a run, no hand-edited results, no
baseline weakened, evaluation code changed only for all methods and logged, every surviving loss reported. Where the goal and the
constraints conflict, the constraints win and the paper says so.

## Phases
0. Deficit inventory from the V3 report → `V5_DEFICITS.md` (done).
1. Decision rule (CPU, cached V3 evidence): `code/v5_rule_study.py`. Candidate rules band / crisp / WMC / credal / two-tier
   (certified CRC tier + credal tier), operating points on V3 DEV only. Decides the V5 deployed rule.
2. Evidence (GPU 8/9 via queue_vn89): OWLv2 boxes + 2×2 tiles + Grounding-DINO for the V3 (600), V2 (600) and historical (450)
   images (`scripts/vnext/oc_v5_evidence.py`; MLLM margins already exist). Calibrator per benchmark fitted on that benchmark's DEV
   leaf labels only. Selective second source (Table 24) kept as a DEV-selected option.
3. Acquisition (CPU): exact expected-cost-optimal adaptive policy by subset DP under the independence prior; proof-guided fallback for
   formulas above the DP budget. Compared with prevalence, proof-guided, information gain (all answer-preserving by Theorem 7).
4. Cost (GPU, exclusive): batched leaf suffix forwards + selective detector + optimal acquisition vs the cached in-context baseline,
   same process, interleaved, W1–W4. Reported as measured.
5. Re-run every GROUND-evidence-based baseline row (B2 controlled, WMC, reasoning-only 7B with the new leaf decisions) on the new
   evidence so comparisons stay controlled. In-context baselines do not use the evidence and are unchanged.
6. Fresh confirmatory split: PartialMix-V5 / Bool-V5 on 600 further COCO val2014 images never used before; V5 rule, hypotheses and
   analysis script locked (hash) before any model output exists on them; run once.
7. Paper V5 (`paper_v5/`): full rewrite in LaTeX, all numbers from macros generated from result JSON, checker must pass; losses stated.

## Out of scope
The trained GROUND MLLM (V3 Appendix E): a different system; removed, as in V4. Its deficits are not addressed here.

## Progress log
- 2026-10-20: inventory written; rule study started on cached V3 evidence; detector evidence smoke job submitted (V5J1ev_smoke).
- 2026-10-20: V5 benchmarks built on 600 fresh val2014 images (`build_v5_heldout.py`): PartialMix-V5 DEV 1,200 / TEST 2,400 (800 per
  state), Bool-V5 DEV 1,240 / TEST 3,200 (72 concepts, T4–T12; T11/T12 share variables in mixed polarity). Gold verified with the
  compiler: 0 mismatches (`results/v5_gold_verification.json`). No model has run on these images; the protocol lock comes first.
- 2026-10-20 01:10Z: decision family fixed (`prereg/v5_rule_config.json`): crisp, band, product/Gödel/two-level/Frank aggregation with
  exact bounds over free externals, and band→aggregation hybrids; DEV-accuracy selection. Post-hoc check on V3 TEST with a DEV-refit A4
  table: PartialMix selects hybrid_product → 96.70 (crisp 96.52, WMC 96.48, V3 band 94.46); Bool-V3 selects frank:10 → 91.15 (WMC 91.21,
  two-level 91.33, V3 band 90.33; spread within noise). Pipeline smoke test runs end to end on the V3 files. Acquisition study (tmux v5acq)
  and detector evidence (3 GPU jobs) still running; batching benchmark queued; post-lock chain (tmux v5chain) waits for the LOCKED marker.
- 2026-10-20 01:45Z: end-to-end dry run of `v5_confirmatory.py` on the V3 files (A4 table) completed in 20 min; it exposed two script bugs
  (non-inferiority margin passed in fraction units; acquisition oracle taken from the CRC tier, which compresses policy differences) — both
  fixed before the lock. V2 post-hoc under the final selection rule: Retail-CLOSED 94.04 (product; B2-32B-CoT ties with 25/25 formulas,
  B1-c 91.58), Retail-OPEN 0.0% unjustified NO at 94.0 open accuracy (B1-c conversion 91.6), Bool-V2 93.49 (product; B2-32B-CoT 92.63,
  Δ +0.86 [0.00, 2.47]; V3 reported 92.63 for itself). Own variants Gödel/Frank-100 above the deployed member on Retail within CI.
