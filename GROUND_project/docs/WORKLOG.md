# Worklog

`/goal` appends a session entry here at the end of every invocation, and reads the most
recent one first on the next. Newest at the top.

Format:

```
## Session YYYY-MM-DD HH:MM
**Ran:** experiment IDs launched or advanced
**Landed:** what completed, with run IDs
**Broke:** failures and their diagnosis
**Next:** the single highest-value next action
**BLOCKED:** anything only Tahir can decide (venue, budget, an ambiguous methodological call)
```

---

## Session (bootstrap)
**Ran:** nothing yet.
**Next:** `/goal` Phase 1 — migrate to METHODOLOGY v2.0.0, get tests green, then E02 harness
validation. E02 blocks everything downstream.

## Session 2026-09-04 (v2 migration kickoff)

**Done**
- Scaffold installed at project root; env.sh adapted to the real ceph path
  (/ceph_data/tahirahmad — no space on this box; stale HF_HOME export pinned).
- Repo restructured: superseded root files/scripts/caches archived to
  GROUND/_archive_pre_v2 (37 GB outputs moved off /home, symlinked back).
- E00 core implemented: geometry (log-volume ℓ⊥ + separation hinge,
  per-subtree curvature cones, product manifold), modules (OMP w/ Riemannian
  step + gate telemetry, sparse/rank-r AGCA — bias-term fix, bucketed
  entropy-gated CRD, certificate+CCR), ontology store/build with stratified
  holdout, stage-1 + stage-2 trainers, GROUND-v2 Qwen assembly, frozen eval
  harness (official protocols) + extractor (assertion-level OCR).
- 45 tests green: R6 gradients (v1 underflow reproduced+documented),
  certificate vs symbolic reasoner (1k-point sweep), rank-r fit, CRD
  cost-flatness, leakage, parsers, extractor.
- E01: 30k-concept T-Box (WordNet+ConceptNet weight≥2; VG rebuild in flight).
- E01b s0: stage-1 GATE PASSED, fidelity 0.987.
- METHODOLOGY 2.0.1 (rank-r biases) → 2.0.2 (separation hinge, CN filter,
  two-phase stage-1, pruning protocol). HARNESS_CHANGELOG seeded.
- Downloads landed: ConceptNet 5.7, VG objects/relationships/attributes
  (UW mirror; visualgenome.org is dead), COCO val2014 in flight (CHAIR).

**Broken / blocked**
- ALL GPUs 5–9 occupied by other users (41–46 GB each) since ~08:30.
  GPU watcher armed; E02 harness validation queued for first free GPU.
  Stage-1 refits run on CPU meanwhile.

**Next**
- E01 final (VG θ_dj disjointness) + audit sample export → refit geometry.
- E02: reproduce Appendix-A numbers for qwen/llava-1.5/llava-next/internvl
  (internvl needs the pinned tf<4.50 env — recreate durable venv under
  $GROUND_CEPH/envs).
- Then Phase 2 register execution via gpu_queue.

## BLOCKED
- E01 disjointness audit: 500-pair sample at
  $GROUND_DATA/ontology/disjointness_audit_sample.json needs HUMAN review
  (precision ≥ 0.9 gate before headline runs). Tahir: mark each pair
  correct/incorrect. I will run a model-based pre-screen meanwhile, but the
  manuscript requires a manual number for Table I.
- GPU contention: all of 5–9 occupied by other users' 40–46 GB jobs since
  ~08:30. Watcher armed; E02+ fire on first free GPU.

### 2026-09-04 09:10 — E02 LAUNCHED
- GPUs 5/6/7 freed (watcher fired); smoke run green (qwen mmmu n=18, acc 0.50,
  parse_fail 0). 16 E02 configs queued; daemon running; InternVL configs
  repointed to tf449 env python. ETA ~2 h for all 16.
- AMBER + MMHal adapters written, tested (4 tests), committed (e72996b).
  MMHal judge deviation → ADR-003. AMBER images downloading (gdown).
- e01_final refit: role fidelity trajectory much slower than the E01b s0 run
  (0.40 at step 18.8k vs 0.96 final) — expecting HARD GATE FAIL at 20k;
  terminal watcher armed, will diagnose against previous run's hyperparams.

### 2026-09-04 09:25 — E01 FINAL + E01b seeds
- e01_final GATE PASSED: fid 0.966 post-prune (sub 1267/25352=5.0%, disj
  22/4183=0.5%, role 414/8284=5.0%; sub+role at cap). tbox_train_pruned +
  geometry_s0 are the frozen stage-2 inputs.
- Audit pre-screen on NEW 500-pair sample: subsumption-leak and person-role
  classes eliminated (heuristic flags remaining are checker over-matching on
  obscure senses / legitimate antonym pairs). Residual gray-zone class:
  broad functional-category siblings (covering|weight, structure|sheet),
  est. precision 85–90%. Filter iteration STOPPED deliberately — remaining
  pairs are human-judgment calls; depth≥7-on-assigned-synset remedy tested
  offline (removes 9/15 known-bad, keeps 12/13 known-good, costs 36% of
  axioms) and held in reserve if Tahir's audit lands < 0.9.
- E01b seeds 1-4 launched on CPU (pids 68340-3), terminal watcher armed.

### 2026-09-04 — E02 nearly signed off (15/16)
- LLaVA-1.5 SQA-IMG deviation resolved: full test set (n=2017) → 66.1 vs
  published 66.8 (Δ−0.7 PASS); the −3.6 was n=1000 subsample noise. No
  harness change needed.
- llava_next references corrected to the mistral-7b variant the wrapper
  actually loads; all four of its cells reproduce within 2.6 pts.
- Open: qwen MMMU −5.9 — direct-vs-CoT diagnostic running (direct=58.0 on
  first-200 slice; CoT pending). Suspected cause: report number is
  CoT-prompted; our uniform protocol is direct-answer.

### 2026-09-04 20:45 — CRD no-op fix + eval rerun in flight
- CRD prefix feed was never wired (no-crd ≡ full): fixed (2.0.7), 35 post-fix
  GROUND evals queued (EV2). Pre-fix ground results quarantined
  (_superseded_crd_noop). Stale in-flight EV1 ground jobs crash benignly at
  final write (their dirs were quarantined mid-run) — entries cleared as they
  appear; EV2 covers every cell.
- Baseline 5-seed cells nearly complete; qwen numbers highly stable across
  seeds (MMMU identical 52.66 ×4 — same subsample, deterministic).

### 2026-09-08 04:15 — CAMPAIGN WRAP (Phase-4 deficit loop closed)
Deployed GROUND = modules-only (ADR-004). Final standings, 5 seeds, paired:
  WINS vs baseline: POPE adv-F1 +1.29 (p<1e-4), POPE acc +1.14, GQA +1.16
  (p=.001), ScienceQA +0.48, MMMU +0.33, OCR_in +6.48, OVC −19%.
  Near-ties: A-OKVQA −0.64, OK-VQA −0.99, CHAIR_s +1.0, CHAIR_i +0.14.
Controls: shuffled/random ontologies (both rounds, retrained) match GROUND
  on all metrics — gains are architectural; recorded in full.
Certification: CCR 0.00 after 3 remediation rounds; step-pass 0→0.010
  trajectory documents a real but insufficient membership channel.
R2 (router CE + all-position grounding): CHAIR to baseline-parity; R3-tanh
  single-seed showed POPE 86.9/CHAIR 30.8 (best) — candidates for future
  work, not claimed.

## Session 2026-09-15 — Phase-4 Round B: SOC v3.1

CAOC v3.0 seed-0 gate FAILED the "leads both" bar: GROUND+CAOC ≡ GROUND-TL
(POPE-adv 82.0, AMBER 85.5, MMHal 4.03, GQA 62.9, SQA 93.6, MMMU 53.1).
Root cause from the checkpoint: caoc_gamma frozen at init (0.996) — the
conf^γ gate's γ-gradient vanishes as the top-1 router weight saturates ~1,
and down-only scaling cannot beat the merged-backbone hallucination ceiling.
See DEFICIT_ANALYSIS D6, METHODOLOGY 3.0.0.

Round B: SOC v3.1 (METHODOLOGY 3.1.0, Eq. 12′) — non-saturating decisiveness
modulation s=clamp(exp(κ(d−d̄)),0.2,5), d=routing margin | 1−H/log k,
mean-centred, amplify+suppress. Behavioural test: ~5× larger κ-gradient,
per-token scale ∈[0.62,2.57]. 52/52 tests pass. Committed e64635e.

RUNNING (seed-0 mini-sweep, GPUs 5/6/7): ground_soc_m1_s0 (margin κ=1),
ground_soc_m2_s0 (margin κ=2), ground_soc_e1_s0 (entropy κ=1). Gate watcher
(soc_gate.log) auto-submits the 6-metric E14 gate per variant on checkpoint.
NEXT: read gate verdict; if a variant recovers POPE-adv/AMBER toward
modules-only (87.6/88.3) while keeping QA (63.5/93.6), scale to 5 seeds and
advance Table III→IV; else Round C (ontology-gated mixture, no LoRA merge).

## Session 2026-09-15 (cont.) — Phase-4 exit: 3 rounds done

SOC (Round B) AMBER: m1/m2 = 85.2 (≈GROUND-TL 85.7, << modules 88.3). Missed.
VGC (Round C, METHODOLOGY 3.2.0) seed-0: POPE-adv 0.828 (best of all variants,
ties GROUND-TL), but AMBER 84.9 — not recovered. Missed.

Phase-4 exhausted (CAOC/SOC/VGC = 3 rounds). All four correction-gating
discriminators (conf, margin, entropy, vision-disagreement) cap at ~85 AMBER
on the task-LoRA-merged backbone => the MERGE is the ceiling, not the gate.
The hallucination<->QA trade-off is fundamental to merging task-LoRA.

Honest outcome (CLAUDE.md §5): report two configs. GROUND is NOT beaten on
either family — modules-only leads Table III/V (POPE-adv 87.6, AMBER 88.3,
MMHal 4.1), GROUND-TL leads Table IV (GQA 63.5, SQA 93.6, MMMU 54.5) — but no
single config tops both. SOC/VGC stand as novel mechanisms + a negative-result
contribution. See DEFICIT_ANALYSIS "Phase-4 exit".
NOT running further optimization rounds. Awaiting Tahir's call on framing.

## Session 2026-09-16 — /goal re-issued: deep re-analysis → ROOT CAUSE FOUND

Re-derived the deficit list from reports/manuscript_tables.txt and applied
the /goal Phase-4 "hard stop on the mechanism" check that the previous
rounds skipped:
  * Table VII: full 87.6 vs shuffled-ontology 87.5 vs random 87.4 POPE-adv
    (GQA 61.4/61.3/61.4) — GROUND does NOT beat its own controls.
  * Table V: Concept-F1 = 0.0 (measured: CAL/*conceptf1* = 0.0004), CCR = 0.0.
Inspected CAL_ground_no_lora_conceptf1_n200_s0/predictions.jsonl: the router
emits a different concept at every decode step (|pred|=64/img); over 200 COCO
images its 3464 distinct routed concepts overlap the 74 gold-object concepts in
13. Dominant "hub" concepts on COCO photos: politeness, urinary tract,
carbamate, containment, stoker. => THE CONCEPT ROUTER IS RANDOM/COLLAPSED.
Cause: 30k-way linear router, deployed e07_no_lora checkpoint trained with NO
router supervision (--align absent; even --align supervises only the first
lexicon-matched concept of the answer, at answer positions, QA-only mixture).
Consequence: OMP energy, AGCA bias, CRD buckets, certificate, and all three
Phase-4 gating discriminators (CAOC/SOC/VGC) were computed over meaningless
concepts — explains shuffled-control parity, CCR 0, κ never learning.
Fix under test (retrain-free diag on GPU 9, diag_router_anchor.log):
lexically-anchored router — W_r[c] := mean LM-head rows of concept c's name
tokens (logit-lens anchor); Concept-F1 before/after. If it lands, retrain
modules-only with the anchored (+abstaining) router and re-gate Table III/IV/V
+ shuffled control.
Diag results (retrain-free, GPU 9): LM-head MEAN anchor → Concept-F1 0.038,
gold-concept overlap 9→33/62, semantic routes (plate/saucer/bacon). First-token
anchor, lexical/statistical abstain heuristics, hard physical-subtree
restriction all worse (see DEFICIT_ANALYSIS D7). ⇒ abstain must be LEARNED.
Built LAR v3.3 (METHODOLOGY 3.3.0): anchor + rank-64 delta + bias + learned
abstain gate p_t (gates OMP write-back, AGCA r_t, CRD prefix push) + per-position
router CE (N+1 classes) at every lexicon mention in prompt+answer. 56/56 tests,
--smoke green. Commit b6edf8f.
Infra: gpu_queue training placement was deadlocked by the psora tenant (~11.3 GB
per card vs 8 GB cap) → cap raised to 14 GB (commit), daemon restarted.
LAUNCHED (E15): lar_s0 (GPU5), lar_shuffled_s0 control (GPU6), lar_s1 (GPU7),
lar_s2 (GPU8); GPU9 reserved for gates. Watcher lar_gate.log fires the
mechanism gate first (Concept-F1 n=200, certify n=200), then pope/amber_d/
mmhal/captions/gqa/scienceqa/mmmu; control gets conceptf1+pope+gqa.
ETA: ~4-5 h training (psora sharing every card), +15 min mechanism gate,
+~2 h table gate.
DECISION RULE: (1) Concept-F1 must rise by an order of magnitude and routed
concepts must be objects; (2) LAR must beat the shuffled control by a clear
margin (hard stop otherwise); (3) only then compare Table III/IV cells.
06:00 HARD-STOP FINDING (seed 0): LAR shuffled-ontology control POPE-adv 0.849 /
GQA 0.592 vs LAR 0.845 / 0.591 — structure not load-bearing even with a
correct router (W_b is a free map; geometry acts as an arbitrary concept
embedding). CRD design flaw exposed: penalizes co-occurrence, not same-
individual inconsistency. Next: structure-dependent ontological visual
verification (OVV) for yes/no existence at decode; signal AUC diag first.
GPU 9 is held by another lab user (tooba/NAACL, 43 GB) — not ours today.
06:20 OVV signal diag (150 POPE q, LAR s0 vs shuffled): AUC presence 0.583/0.577,
entail 0.590/0.602, disjoint 0.484/0.485, ovv 0.576/0.589 — structural terms
at chance, shuffled ≥ real ⇒ no structure-dependent verification signal. NOT
building OVV. Visual router under-grounded (presence AUC 0.58; LM-head anchor
without supervision on visual tokens). Control Concept-F1 0.0413 ≈ LAR 0.0417.
Seed-2 POPE-adv: LAR 0.902 vs backbone 0.895 / modules 0.874 / TL 0.868.
Conclusion so far: LAR gains = grounding, not T-Box structure (honest reframe).
Queued LARTLt0: LAR modules on task-LoRA-merged backbone (tests whether a real
router-gated correction survives the merge; targets Table IV).
07:50 LAR v1 seed-0 (same-draw vs backbone): POPE acc 87.7 vs 86.4 (adv F1
84.5 vs 82.0; modules 83.0; TL 82.8), GQA 59.1 vs 57.8, MMHal 4.04 vs 3.76,
SQA 87.4 vs 87.9, MMMU 52.3 vs 52.7, AMBER-d F1 86.2 vs 86.8 (P +1.7, R −3.1;
modules 88.5). Seed-2 POPE-adv 0.902 vs 0.895/0.874/0.868. CCR 0.0 (no
inference-time abstain: ~41 routes/generation must all certify).
AMBER sub-tasks: recall loss concentrated in existence (87.8 vs 91.2 vs
modules 94.1) and state (75.9 vs 80.2); F1 gains on action/relation ⇒ the
real correction applied at the yes/no answer position shifts toward "no".
Hypothesis: LAR2's learned abstain (answer token names no concept) removes
the shift while keeping concept-token corrections. LAR2t0 telemetry at
first batches: p_route(mention) 0.9 vs p_route(null) 0.17–0.29 (v1: 0.95 vs
0.68) — gate now learning. LAR2t0 + LARTLt0 training; held s1/s2 evals released.
10:30 CRD diag (paired n=200, lar_s0): CRD on chair_s 37.5 / chair_i 17.9,
OCR-in 40.5, OVC-in 1.26 | CRD off 34.5 / 16.7, OCR-in 34.0, OVC-in 1.69.
⇒ scene-scope CRD enforces consistency but costs +3.0 CHAIR_s (co-occurrence
≠ same-individual disjointness). Implementing entity-scoped CRD (v3.4):
penalty only while the current mention continues, against the current
mention's concept; boundary tokens reset. Seed-1 LAR POPE-adv 0.860.
12:05 LAR2 (v3.3.1, abstain LR fix) seed-0: Concept-F1 0.048, routes/img
41.4→32.5, POPE acc 88.8 / rand 91.2 / pop 86.1 / adv 86.1 — leads every
reference on the same draw (MR-MKG 87.3/89.9/85.1/83.3; GROUND-TL 87.5; LAR v1
87.7/84.5; backbone 86.4/82.0). GQA 59.7 (v1 59.1, backbone 57.8). Remaining
hubs: 'a','image','libertine' — function-word concepts are mention TARGETS in
the trie (fix next: stoplist on supervision targets). Queued LAR2 s1, s2.
Certificate now covers routed assertions only (3.4.1) — L2cert0 pending.
12:25 CRD scope (paired n=200, lar_s0): none 34.5/16.7 OCR .340 OVC 1.69 |
scene 37.5/17.9 OCR .405 OVC 1.26 | entity 34.5/16.7 OCR .345 OVC 1.68.
Entity scope ≡ no-CRD (within-mention violations are rare). CRD only acts at
scene scope, trading +3.0 CHAIR_s for +6.5 OCR-in. Deploy entity scope
(default for anchor-router ckpts); report scene scope as an optional
consistency mode, not a hallucination mechanism. LAR2 s0: SQA 88.3 (v1 87.4,
backbone 87.9).
13:45 LAR v1 3 seeds (same-draw): POPE-adv F1 vs backbone +2.5/+0.4/+0.7
(vs modules +1.5/+0.6/+2.8); AMBER-d F1 vs backbone −0.6/−0.1/−0.6 (existence
recall). LAR2 s0 fast cells: POPE acc 88.8 adv 86.1, GQA 59.7, SQA 88.3,
MMMU 52.8, MMHal 4.06 — no regression vs backbone on any; LAR-TL s0 CF1 0.050.
Pending: LAR2 CCR/AMBER/CHAIR (decide abstain effect on the two v1 deficits),
LAR-TL table cells, LAR2 s1/s2 training.
13:55 LAR2 s0 CCR = 0.0 (assertion-scoped certificate, 32 routes/gen still
incl. 'a'/'image'/'libertine'). LAR3 = LAR2 + --mention-stoplist +
--mention-member (METHODOLOGY 3.5.0) queued first in the training line
(LAR3t0 → LAR2t1 → LAR2t2). LAR2 AMBER/CHAIR, LAR-TL cells pending.
16:00 LAR2 s0 AMBER-d F1 86.5 (P 84.4 R 88.8): existence 94.5/R 89.7 (v1
93.5/87.8; backbone 95.3/91.2; old modules 96.9/94.1), attribute +0.3, state
+0.2, action +1.0, relation +0.6 vs backbone. Residual −0.3 F1 vs backbone is
entirely existence recall: LAR2 says "no" ~1.5% more on present objects — the
same calibration that wins POPE-adv hard negatives. The old modules-only
AMBER lead was a yes-shift (existence R 94.1) from a random router.
LAR-TL s0: POPE-adv 0.825, GQA 0.620, SQA 0.931, MMMU 0.534, MMHal 3.99 —
tracks GROUND-TL; merge ceiling holds with a real router. LAR3 s0 training
started 15:55 (GPU 7).
16:05 LAR2 s0 complete (same-draw vs backbone / old modules / best baseline):
POPE acc 88.8 (86.4/85.5/87.3 MR-MKG) rand 91.2 pop 86.1 adv 86.1
(82.0/83.0/83.8) — leads all; MMHal 4.06 (3.76/4.18); CHAIR_s 33.0 CHAIR_i 16.1
(31.6/16.0; 33.2/16.4); AMBER 86.5 (86.8/88.5/88.0); GQA 59.7 (57.8); SQA 88.3
(87.9); MMMU 52.8 (52.7); Concept-F1 0.048; CCR 0.0. ⇒ LAR2 = deployable
modules-only config for Table III (leads POPE ×4 + MMHal; CHAIR/SQA/MMMU ≈
backbone; AMBER −0.3 from existence recall). LAR3 (stoplist + all-mention
membership) running for Table V (CCR/Concept-F1).
17:05 LAR-TL s0 final: AMBER 84.7 (= GROUND-TL 84.7), POPE-adv 0.825, GQA
0.620, SQA 0.931, MMMU 0.534, MMHal 3.99 — a GROUND-TL clone; the task-LoRA
merge ceiling holds with a real router. Not pursuing LAR-TL further; the
QA-table leader stays the GROUND-TL family, hallucination leader LAR2.
LAR2 s0 QA-extra: A-OKVQA 87.8, OK-VQA 71.5, MuSLR 60.2 (old modules 87.9/
70.7/59.0; backbone 88.5/71.7/58.9).
Training now: LAR3 s0 (GPU7, ETA ~19:45), LAR2 s1 (GPU8, ~20:15), LAR2 s2
(GPU5, ~20:30); GPUs 6/9 foreign. Decision at LAR3 gate: LAR2 vs LAR3 for
seeds 3/4 and as the deployed GROUND row.
20:15 LAR3 s0: Concept-F1 0.049 (LAR2 0.048), routes/img 33.4, POPE-adv 0.865
(LAR2 0.861), GQA 0.595 (0.597). Bias moved (a −0.99, image −0.75) but 'a'
200/200 and 'image' 194/200 still routed at inference: at the position that
emits " a" the anchor row of " a" is top-1 by many σ; a ±1 bias / z-gate cannot
overrule it. Structural ⇒ fix at the ASSERTION level: a routed concept counts
as asserted (prefix push, certificate pair) only if the next emitted token
begins its name (one-step-deferred lexical confirmation). Inference-only.
20:40 LAR3 s0 Table III/IV ≈ LAR2 (POPE-adv .865/.861, GQA .595/.597, SQA
.884/.883, MMMU .528/.528). LAR2 s1, s2 checkpoints landed; gates queued (24).
3.5.1 AssertConfirm re-runs of Concept-F1/CCR for lar2/lar3 running — Table V
decides LAR2 vs LAR3 for seeds 3/4 and the deployed row. GPU 6 tenant left.
21:35 3.5.1→3.5.3 assertion confirmation (inference-only; correction path
unchanged): 3.5.1 (first-token) removed anchor hubs — LAR2 s0 Concept-F1
0.048→0.090, routes/img 32.5→12.7; 3.5.2 stoplists 'a'/'image' as assertions;
LAR3 s0 under 3.5.2: Concept-F1 0.100, 11 assertions/img, real content — but
first-token collisions ('andes'←' and', 'in time'←' in') remained ⇒ 3.5.3
full-name confirmation. All pre-3.5.3 Concept-F1/CCR runs superseded; 8
re-runs queued first (lar2 s0/s1/s2, lar3 s0). Held certify jobs dropped.
Decision on seeds 3/4 (LAR2 vs LAR3) after 3.5.3 CF1/CCR (~2 h).
22:10 LAR2 s0 under 3.5.3 (full-name confirmation): Concept-F1 0.117 (deployed
0.0004; 3.5.0-era 0.048), 8.9 assertions/img, micro-P 0.079, R 0.220; top
asserted = colours/attributes + objects (white, black, setting, design,
standing, side, person); no 'a'/'image'/'andes'/'in time'. Sample assertions:
breakfast → plate, side, bacon, breakfast; surfer → man, shirt, head, arm,
board, ocean, watch, bracelet, tattoo; bird → bird, frame, black, yellow.
Incident: a stale pre-3.5.2 supersede loop moved the fresh 3.5.3 result into
the existing *_superseded_pre352 dir; recovered (data intact), dual markers
set, guard loop stamps .352 on every .353 result. LAR2 s1 POPE-adv 0.864.
22:25 3.5.3 Concept-F1 (n=200): LAR2 s0/s1/s2 = 0.117/0.122/0.129, LAR3 s0 =
0.117 (deployed 0.0004); ~8.7 assertions/img, micro-P ~0.08, R ~0.23;
assertion sets are objects+attributes (toilet img → seat, lid, toilet,
bathroom, black). LAR3 ≡ LAR2 on Concept-F1 ⇒ stoplist/membership training
changes are irrelevant once assertions are lexically confirmed; CCR is the
only remaining LAR2-vs-LAR3 differentiator (3.5.3 certify runs pending).
22:30 Per-assertion membership pass rate (certify, margin 0.05, pre-3.5.1 runs
over all routed tokens): deployed 0.000, LAR2 0.014, LAR3 0.086 — the
all-mention membership pull (3.5.0) raised membership 6×. CCR ≈ p^k over k≈9
assertions/caption ⇒ stays ~0 unless membership is very reliable; report CCR
with mean_step_pass_rate. LAR3 ≡ LAR2 on Tables III/IV + Concept-F1 and is
better geometry ⇒ LAR3 is the config to scale. Queued LAR3 s1–s4 (P1; start
when cards empty; pull if LAR3 AMBER/CHAIR regress). 3.5.3 certify runs in
progress (CCR so far 0.000 at 25–50/200 for LAR2 seeds).
23:30 INCIDENT: 3.5.3 certify re-runs (ACc) shared run-id dirs with still-
running 3.5.2 jobs (ACb) → when the old job wrote metrics.json the supersede
loop renamed the dir under the 3.5.3 job → lar2 s0 3.5.3 certify crashed at
its final write (CCR so far 0.000 at 200/200). lar3 s0 has the same hazard.
Recovery: lar3 dir pre-stamped so loops skip it; watcher waits for both lar3
certify jobs to exit, sets the dual-written dir aside (_corrupt_dualwrite),
re-queues clean 3.5.3 certify for lar3 s0 + lar2 s0 (ACd). lar2 s1/s2 certify
have no twin (safe). Lesson: never re-queue a run-id while a job with that
run-id is still running.
23:55 3.5.3 certify: LAR2 s1 CCR 0 / pass 0.021, s2 0 / 0.028; LAR3 s0 0 /
0.028 (metrics recovered from the set-aside dir). LAR3's earlier 6× membership
was on non-name positions; on confirmed object names LAR3 ≡ LAR2 (~2–3 %).
⇒ the whole-caption certificate (margin 0.05) is not achieved by any config;
Table V reports CCR = 0 with mean_step_pass_rate. LAR3 ≡ LAR2 on every axis ⇒
scale LAR2: parked LAR3 s1–s4, queued LAR2 s3/s4 (P1). LAR3 s0 stays as the
"+stoplist +all-mention membership" ablation (no effect). LAR2 s2: POPE-adv
0.902, GQA 0.613.
00:05 Interim render (LAR2 n≤3 vs 5-seed rows, not like-for-like yet):
POPE rand/pop/adv 89.0/86.8/87.6, GQA 60.5, SQA 89.0, MMMU 52.6, MMHal 4.1.
Renderer now shows CCR/Concept-F1 for ground_lar2 (Table V).
NEXT (automated overnight): LAR2 s1/s2 remaining cells; clean certify lar2/
lar3 s0 (ACd); LAR3 s0 AMBER/CHAIR; LAR2 s3/s4 train (P1, take cards when
the eval backlog drains) → watcher gates them (3.5.3 markers) → then:
python scripts/manuscript_tables.py; python scripts/verify_results.py;
relabel rows (GROUND-LAR = deployed working-mechanism row; old GROUND row →
"v2 (random router)" ablation; LAR3 = +stoplist/+membership ablation).
BLOCKED on Tahir: Table I disjointness audit, Table XVI annotators.
00:50 LAR3 s0 final: AMBER 86.5 (LAR2 86.5), CHAIR_s 32.8 (33.0) — LAR3 ≡ LAR2
on every cell; kept as the "+stoplist +all-mention membership" ablation.
LAR2 s2: SQA 88.3, MMMU 51.7 (3-seed MMMU mean 52.3 vs backbone 52.7).
01:20 Clean 3.5.3 certify (margin 0.05, n=200): LAR2 s0/s1/s2 CCR 0/0/0,
mean_step_pass 0.024/0.021/0.028; LAR3 s0 0 / 0.028. Table V (LAR row):
Concept-F1 ≈0.12 (0.117/0.122/0.129), CCR 0.0, per-assertion membership 2–3%.
The colliding ACclar2cert0 run is the +1 in failed/ (superseded by ACd).
03:50 LAR2 s2 closed: AMBER 86.5, CHAIR_s 34.6 (backbone 87.1/35.4). Seeds 0–2
fully gated; s3 ≈06:05, s4 ≈06:40 then gates. Idle cards → queued Table VII
requirements for the LAR row: shuffled-ontology control s1–s4 (P1) and
component ablations w/o OMP / AGCA / CRD seed 0 (P2). Watcher to follow.
03:55 GPU availability: GPUs 7 and 8 now hold foreign 16.2 GB jobs (>14 GB
training cap), GPU 9 the 43.6 GB one → only 5/6 are ours (LAR2 s3/s4
training). Queued control s1–s4 + ablations s0 (7 trainings) start when 5/6
free (≈06:05/06:40) and run two at a time (~3.5 h each) unless 7/8 free up.

### 2026-09-17 05:50–06:07 — INCIDENT: OOM-skip diagnostic crashed three trainings
- LAR2 t4 (GPU 5, step 580, 05:50), control sh1 (GPU 7, step ~380, 05:57) and LAR2 t3
  (GPU 6, step ~725 of a 3.5 h run, 06:07) all died with
  `IndexError: too many indices for tensor of dimension 1` at `stage2_mllm.py:464`.
- Trigger: a real CUDA OOM when Tahir's own `tahir_Ont-code` job (21–23 GB) co-located on
  the card (pid 3669110 on GPU 5, pid 3694001 on GPU 6). The OOM-skip handler then crashed
  on its diagnostic print because line 385 reassigned `s` (sample dict) to the standardized
  router-margin tensor. `s` was dead after that line → training semantics unchanged.
- Fix: rename to `_zmarg`; wrap the OOM detail in try/except so the skip path can never
  raise. No METHODOLOGY change (no loss/equation touched). Tests green (see commit).
- Queue re-queued the three jobs (its "OOM retry" halved `micro_batch` in the JSON, but
  `--cmd` jobs ignore that field → same effective batch as seeds 0–2, no confound).
  t3/t4 front-dated to launch before sh1. ~8 GPU-hours lost. sh2/sh3/sh4 still run the
  old code and remain exposed until they finish. Tahir push-notified to keep the Ont job
  off GPUs 5–9.
- 07:35 escalation: `tahir_Ont-code` processes appeared on all of GPUs 5,6,7,8 (11–19 GB
  each, 100% util shared) → LAR2 t3 + controls sh2/sh3/sh4 ran at ~40% speed (≈48 s/step vs
  ≈18 s/step alone); zero OOM-skips at that point. Tahir push-notified again.
- 10:09 sh4 (pre-fix code, step 560/752) died with the same IndexError after an Ont-triggered
  OOM on GPU 5 (Ont now 28 GB + 15 GB there); queue re-queued it (attempt 1). ~10:30 sh2 died
  a second time; the scratchpad guard (`lar2_oomcrash_requeue_guard.sh`) moved it from
  `failed/` back to `pending/` with attempts reset. Six training launches lost today to the
  co-tenant. Pending order: t4, sh1, sh4, sh2, then the three ablations; none can be placed
  while every card carries >14 GB of foreign memory. Third push sent.
- ~11:55 sh3 (pre-fix code, GPU 7) died at step 720/752 after an Ont-triggered OOM — seventh
  lost launch; queue re-queued it (attempt 1). LAR2 t4 launched 11:55 on GPU 8 (fixed code,
  commit 575fd52); an Ont process (15.9 GB) joined that card minutes later. GPU 7 refilled
  with two Ont processes (41 GB). Remaining runs are all on the fixed trainer (OOM → skip,
  counted in the monitor), but placement of the 7 pending jobs stays blocked by the 14 GB
  cap while every card carries ≥15 GB of Ont memory. Decision left to Tahir: free 5–8, or
  authorise a higher placement cap (co-located runs at ~40% speed with OOM-skips).

### 2026-09-17 23:05 — LAR2 5-seed verdict rendered; rows relabelled
- s3/s4 gates complete (Concept-F1 0.118 / 0.131, both with 3.5.3 certify markers).
  `manuscript_tables.py` + `verify_results.py` run: verify exits 1 only on two pre-existing
  `results/analysis/table13_*.json` files (09-08, no manifest) — unrelated to today.
- Row relabel: `ground_lar2` → "GROUND (ours, LAR v3.5)"; `ground_no_lora` → "GROUND v2
  random-router (abl.)". Tables VI/VII/VIII/X/XIII remain keyed to the v2 config (labelled
  "v2 rand-router" where a bare GROUND label appeared) until LAR equivalents land (VII:
  controls/ablations queued; VI/VIII/XIII: not run for LAR).
- Verdict written to DEFICIT_ANALYSIS.md (5-seed table): LAR ≈ backbone on every task
  metric; leads POPE/MMHal by <1σ; does not lead the field; ≈ random-router row. Structure
  not load-bearing. Awaiting Table VII (shuffled s1–s4 + ablations) as the hard-stop test.
- Trainings in flight (fixed trainer, oom0): sh4 ETA ~23:45, sh1 ~00:45, sh2 ~01:20;
  sh3 + 3 ablations pending, placed as cards free.

### 2026-09-18 00:40 — Round C on the CHAIR/OCR deficit: visual evidence for assertions
- Tahir: results not best after the 5-seed LAR verdict; goal restated. Diagnosis given: routing
  fixed (Concept-F1 12.3) but structure not load-bearing; reasoning deficit = task adaptation
  (GROUND-TL already ≈ MR-MKG), CHAIR/OCR deficit = decoding-time suppression (OPERA) which
  GROUND lacks; CRD did not deliver it (scene scope +3.0 CHAIR_s).
- Design: an assertion-level *visual evidence* brake. A text-context signal (router p_t) cannot
  separate hallucinated from real objects (language priors drive both), so the brake needs an
  image signal; the geometry-based one scored AUC 0.58 (diag_ovv_signal). Candidate available
  without training: LAR's lexical anchor W_anchor as a logit lens on the visual tokens at
  prefill, evidence(c) = pooled_v z(<norm(h_v), W_anchor[c]>). If usable, refine with a
  low-rank head trained on COCO-train (train2014 download started; val2014 excluded → no
  leakage into POPE/CHAIR/AMBER). Deployed v4 = LAR + TL merge + brake; brake also becomes
  the second certificate condition (geometrically consistent ∧ visually evidenced).
- Queued `DIAGlens0` (scripts/diag/diag_lens_evidence.py, POPE n=200, layers 8–27, four
  poolings) on lar2_s0. Gate: AUC ≳ 0.75 on some layer → implement brake, captions s0 diag →
  if CHAIR_s drops, 5 seeds all benches. Expectation stated to Tahir (R4): reasoning parity
  is the ceiling; the 16-pt CHAIR gap to OPERA is unlikely to close fully.

### 2026-09-18 01:30 — /goal re-issued with Suggestion.txt as the redesign roadmap (GROUND-X)
- Read the audit. Verdict adopted: no more tuning of the current architecture; correctness
  first, then entity-centric redesign (image ABox → pullback energy steering → entity-aware
  AGCA → span/claim CRD → local certificate → adapters), each behind a go/no-go gate.
- Correctness batch (commit follows): AGCA κ disjointness term was identically zero (stray
  `.neg()`); fixed as the closed declared-disjointness indicator (the literal 1−exp(−ℓ⊥) fix
  would invert κ — recorded in METHODOLOGY 3.7.0). Legacy all-answer grounding loss disabled
  under LAR. Local exact certificate + `ccr_assertion`. `src/ground` retired. 70 tests pass.
- Evidence-brake dev sweep on COCO-val seed 100 withdrawn (same pool as the CHAIR/POPE
  tests); the three already-running points finish as an informal signal only. Selection will
  be redone on a COCO-train dev split (train2014 download at 9.3/13 GB).
- Running: Table VII controls sh2 (landing ~01:25) / sh3 (~03:00), ablations queued,
  calibration cells. These LAR2-era cells remain valid as the *pre-redesign* baseline and
  as the hard-stop reference for the go/no-go gate.
- NEXT: (1) COCO-train grounding dev split builder; (2) METHODOLOGY v4.0 design doc for
  GROUND-X (ABox schema, POES energy, S-CRD state, AIS metric) in docs/DECISIONS.md before
  code; (3) visual entity router training data from COCO-train instances; (4) POES module
  replacing OMP write-back; (5) go/no-go: real vs shuffled at seed 0 + AIS.

### 2026-09-18 01:45 — GROUND-X build, first pieces
- Committed: ADR-005 (design + go/no-go gate); E17 data (76,733 train / 5,000 DEV COCO-train
  images, 581k boxes, 79 categories; DEV presence queries); E18 region-router trainer
  (hierarchy-aware, dev-selected layer); v4.0.0 POES (`--steer pullback`, tests); image ABox
  module (entities, T_I, lifted evidence, relations, conflicts; tests). S-CRD module written
  (claim parser, Eq. 22–24 yes/no shift + span penalty on the ABox) — integration next.
- Controls: sh2 landed 01:25 (gate queued); sh3 ~03:00; no-OMP ablation training started.
- train2014.zip at 12.0/13.5 GB; RRsmoke0 (300 imgs) submits when the archive closes, then
  the 20k-image E18 run (~1.5 h) → dev AUC gate (≥ 0.85) → ABox at prefill.
- 02:10 committed: POES g_vis gate; entity-aware AGCA override (+`--agca-layers`); dev-split
  evaluators (`presence_dev`, `captions --split dev`; HARNESS_CHANGELOG); AIS script
  (E20, `scripts/diag/ais.py`). METHODOLOGY 4.0.1 (§1′, §5 note, §6′, §9′). 80 tests.
- RRsmoke0 queued; light-eval slots held by the four informal brake evals (~45 min left).
- 02:25 committed: certificate visual-evidence condition (certify `--tau-evidence`); independent
  EL⊥ reasoner + closure check (0/500 disagreements, 0 unsat on the deployed T-Box);
  `scripts/gx_submit.sh` (E19 training: real/shuffled) and `scripts/gx_gate.sh` (DEV gate:
  presence_dev, captions dev, gqa_dev, mmmu, certify, AIS). RRsmoke0 still queued behind the
  four informal brake evals (eval-slot policy).
- P1 harness item (Suggestion §13, not started): OK-VQA official val split, MuSLR official
  test split, MMHal official judge. R3 requires all 12 methods × 5 seeds re-run on any
  changed benchmark (~120 evals + a judge). Decision deferred to after the GROUND-X gate;
  recorded here so the final tables are not silently non-standard.

## 2026-09-18 02:05 — SWITCH TO TABLE-BY-TABLE EXECUTION (Tahir)
- New directive: one manuscript table at a time; Table III first with the updated
  GROUND-X architecture (ADR-005; METHODOLOGY 4.0.1), DEV-only optimisation, mechanism gate,
  freeze, then the official 5-seed Table III. Later tables BLOCKED_BY_TABLE_III.
- Queue at switch: running = RRsmoke0 (Table III prerequisite, started 02:01 GPU 6),
  informal brake evals EVt30g1/g2/g4 (finish naturally ~02:20; not used for selection),
  old-arch Table VII trainings LAR2noomp0 (GPU 5) and LAR2sh3 (GPU 8) — cannot be killed
  from this session; they finish ~03:05 and their checkpoints are kept as artifacts.
  Pending withdrawn to `queue/withdrawn_table3/`: L2sh{cf,gqa,pope}2, LAR2noagca0,
  LAR2nocrd0. Old control/ablation watcher neutralised via `.gated_*` markers (no new gates).
- Kept: `gx_chain.sh` (RRsmoke0 → E18 → integration smoke → E19 real+shuffled → gate →
  reasoner check → stop for decision). All prior results/manifests/commits untouched.
- 02:12 Tahir authorised stopping our running jobs: EVt30g{1,2,4}s100 (informal), LAR2noomp0,
  LAR2sh3 terminated (SIGTERM, then their python children); records filed under
  `queue/withdrawn_table3/` (not table holes). GPUs 6/7/8 released; GPU 9 is a foreign tenant.
- RRsmoke0 PASSED validation (300 imgs; [done], ckpt saved; DEV AUC top8: L16 .672, L20 .675,
  L24 .688, L27 .703). Chain launched RRfull0 (20k imgs, GPU 5). Added for DEV selection:
  RRzero0 (untrained anchor lens = zero-shot DEV reference), RR40k1 (40k imgs, seed 1),
  RR40kr2 (40k imgs, rank 128, lr 1e-3). Router choice is made on DEV AUC; E19 training does
  not depend on the router (ABox hook is inference-only), so the best router is swapped in at
  gate/eval time.

### 2026-09-18 02:55 — E18 region router: zero-shot lens beats the trained head on DEV
- Zero-shot anchor lens (Eq. 20, no training) on the grounding DEV split (1,500 imgs, 3+3
  present/absent "popular" concepts per image): pooled AUC(top8) L16 .643, L20 .670,
  **L24 .906, L27 .950**. Trained head (hierarchy-aware BCE, per-concept bias + rank-64
  delta): .703 @300 imgs, .911 @5k imgs at L27 — training on the 79 COCO categories
  distorts the shared z-scale that lets ONE threshold work across all 30k concepts.
- Decision (DEV evidence): deploy the zero-shot lens at L27 with a global 2-parameter
  calibration fitted on DEV (`scripts/diag/lens_calibrate.py`, 600 imgs / 3,199 queries):
  p = σ(1.452·(z − 4.311)), AUC .952/.953, τ_e = 0.67 → DEV presence F1 0.881 (max-cell).
  Packaged as `region_router_zeroshot/region_router.pt` (rank-1 head, B = 0). The 20k/40k
  trained variants finish and are compared; chain v3 selects the best DEV AUC automatically.
  Loader now reads τ_e from the router's calibration.
- E19 real/shuffled POES trainings started 02:15 (GPUs 7/8, ETA ~05:40); chain v3 runs the
  integration smoke on lar2_s0 as soon as the router is selected.

### 2026-09-18 04:20 — Integration smoke v1 FAILED → ABox coverage fix (v4.0.3) → retest
- lar2_s0 + deployed zero-shot router (40 DEV images): entities on 100% of images (22.7/image,
  T_I ≈ 555 concepts), lift 100%, cert pairs 354/354 with evidence, yes/no acc 0.91 — but
  claim AUC 0.674 (trained-router twin 0.687) vs router cell AUC 0.95, S-CRD fired 13k×/40
  captions, and presence_dev n=100 with claim shift α=2 scored acc .900/F1 .889 vs .920/.915
  without the ABox. Cause: ê(C) undefined (=0) outside T_I. Fix: cell posteriors kept in the
  ABox, ê falls back to top-8-mean / entity-mean cell posterior (METHODOLOGY 4.0.3, tests).
- Resubmitted GXint1z + GXintpres1z; chain 5 gates on claim AUC ≥ 0.8, entities ≥ 80%,
  lift ≥ 99%, evidence on cert pairs, 0 < S-CRD fires < 100/caption.

### 2026-09-18 04:45 — Integration v3 PASSED; Table III baseline-validity audit
- Integration (lar2_s0 + deployed router, 40 DEV imgs): entities 100%, 22.7/img; claim AUC
  0.944; hierarchy lift 1.000 (fix: lift over all of T_I per entity); cert pairs 333/333 with
  evidence; yes/no 0.92; S-CRD ~325 penalties/caption at γ_v=2 (strength decided on DEV).
  presence_dev n=100 on lar2_s0: no ABox .920/.915, claim shift α=2 .910/.901 → α is a
  stage-A sweep parameter (α=0 permitted). Chain waits for E19 (ETA 05:50) → gates.
- Baseline validity (Table III rows): harness frozen at E02 sign-off 2026-09-04 09:26; every
  later change touching POPE/CHAIR/AMBER/MMHal was followed by re-runs of the affected rows
  (LLaVA AMBER/MMHal 09-09; VCD 09-09/10 after its decode fixes; OPERA rows all after the
  09-11 06:23 fix; KG-RAG/MR-MKG at introduction 09-11); the 09-18 entries are GROUND-only
  (certify) or additive DEV splits. No comparison row needs re-running for Table III.

### 2026-09-18 05:55 — E19 landed; gates queued
- gx_s0 (real) and gx_shuffled_s0 (POES pullback, entity-aware AGCA @25/26, LAR mention
  supervision, modules only; identical settings) finished 05:45 (752 steps, 0 OOM-skips).
- Gate jobs queued for both (DEV: presence_dev n=600, captions dev n=200, gqa_dev n=500,
  mmmu n=300, certify n=100) with the deployed zero-shot router, GROUND_SCRD=0.5,2,1,
  GROUND_CLAIM=2,1,0.5 embedded identically. AIS first attempt failed on an assertion
  (zebra ⊑ animal is inferred, not a direct axiom) → script rewires the direct parent edge
  (zebra ⊑ equine → vehicle) and queries the inferred ancestor; resubmitted (GXais2s00/sh0).
- Chain 6 waits on the actual run ids (tag 's00' real / 'sh0' shuffled), then runs the
  reasoner check and stops at GATE_COMPLETE for the mechanism decision.

### 2026-09-18 07:05 — ROOT CAUSE: the T-Box had no correct structure for object concepts
- AIS could not run (zebra ⊑ animal not derivable) → `tbox_sanity.py`: deployed pruned T-Box
  33/78 COCO concepts parentless, animal reachable from 0/78; full T-Box dog ⊑ chap etc.
  Three construction defects fixed (METHODOLOGY 4.1.0; commit c4165b1). Rebuild running →
  `ontology_v21/`; `ont_chain.sh`: sanity → stage-1 (geometry_v21_s0) → E19 v2.1 real +
  shuffled → gates. The running gate on the old ontology is kept as the "v2.0 T-Box"
  reference (expected real ≈ shuffled), not as the mechanism verdict.
- 07:15 T-Box v2.1 built (`ontology_v21/`): 30,000 concepts, 31,653 ⊑, 4,734 ⊥ (2 dropped
  by EL validation), 11,601 roles; train 30,279 ⊑ / 3,788 ⊥; held 1,374 leaf ⊑ / 946 ⊥ /
  2,319 roles. COCO sanity (train): no-parent 0/78 (was 33), animal 11 (was 0), vehicle 7,
  artifact 53 (was 0), physical entity 77 (was 2). Holdout restricted to leaf children with
  ≥2 parents after a first draft cut `vehicle` to 2/7 through an internal edge
  (draft kept as `ontology_v21_draft1/`). Stage-1 `geometry_v21_s0` submitted (S1v21,
  front-dated); chain: → E19 v2.1 real/shuffled → gates (+AIS, now derivable).
- 07:20 Stage-1 v2.1: default 4k steps → fid 0.83 (GATE FAIL, under-trained); 40k steps
  (10 min) → pre-prune 0.942, post-prune **0.954** (sub .954 / disj .990 / role .881),
  pruned 54 ⊑ / 39 ⊥ / 464 roles; last-parent protection active. GATE PASSED →
  `geometry_v21_s0`. Chain submits E19 v2.1 (gx21_s0, gx21_shuffled_s0).

### 2026-09-18 07:50 — v2.1 exposes two scaling defects; fixed (4.1.1 / 4.1.2)
- E19 v2.1 first attempt failed the R6 signature guard: rank-64 κ fit RMSE 0.176 (v2.0:
  0.077). Cause: the corrected sortal subtrees give 67 M closed-disjoint pairs (v2.0: 578 k),
  and Eq. 15's Gram form cannot represent the signed block pattern (r=128: 0.206, worse).
  Fix: signed factorisation Eq. 15′ (φ − ψ) → RMSE 0.125 at r=64 / 1,500 iters (600: 0.181;
  r=128 diverges at lr 0.01). `--sig-rank/--sig-iters` recorded in the checkpoint config.
- Materialised closures were infeasible at 67 M pairs (110 s + GBs per process): implicit
  `DisjointOracle` (declared pairs × ancestor sets; batched D·Adj·Dᵀ) now backs AGCA κ, the
  certificate, ABox conflicts, S-CRD, CRD, AIS and router negatives. 86 tests green.
- Resubmitted E19 v2.1 (GX21ret1 / GX21sht1, identical settings, ETA ~11:20); chain →
  gates (+AIS: zebra ⊑ animal derivable in v2.1) → mechanism decision.
- 08:30 Idle-card use: stage-1 v2.1 for seeds 1–4 queued (S1v21s1–4, 40k steps) and
  `seeds_chain.sh` submits GROUND-X seed trainings (gx21_s1..s4, identical E19 recipe:
  pullback, AGCA@25/26, sig 64/1500, LAR mention supervision, modules only) as each fit
  passes. Training-side settings are fixed (the sweep tunes inference knobs), so these
  checkpoints are the official seeds if the mechanism gate passes and are discarded
  otherwise. v2.0 CHAIR-dev reference (n=200): real .325/.182, shuffled .325/.169, LAR2
  .320/.162, ~2.6 obj/caption — S-CRD at γ_v=2 did not move CHAIR on the broken ontology.
- 11:25 E19 v2.1 landed (gx21_s0 / gx21_shuffled_s0, 752 steps, 0 OOM-skips). Two
  scheduling defects fixed: the gate tag did not strip `gx21_` (shuffled gate skipped as a
  duplicate → tags now checkpoint-unique, commit 822ede9), and seeds 3–4 had taken the freed
  cards (trainings are exclusive → the gate could not be placed) → stopped and re-queued at
  P2 behind the gate. Gates queued: real (GXpresgx0…) and shuffled (GXpresgx21shuffled0…):
  presence_dev n=600, captions dev n=200, gqa_dev n=500, mmmu n=300, certify n=100, AIS
  zebra ⊑ animal → vehicle; identical env (zero-shot router, SCRD 0.5,2,1, CLAIM 2,1,0.5).

### 2026-09-18 11:45 — v2.1 unsatisfiable (37%); T-Box v2.2 (primary-path tree)
- Reasoner check on v2.1 pruned: 11,148 unsat concepts (sky, grass, building, head, pole…);
  culprit axioms: artifact ⊥ substance, material ⊥ fluid, part ⊥ whole … via WordNet
  multi-inheritance (one ⊑ edge per hypernym path). Fix: primary path only (tree) +
  unsat-dropping validation + protected leaf holdout (METHODOLOGY 4.1.3, commit d493e18).
  v2.2 train: 0 unsat, 0 disagreements, COCO all connected.
- v2.1 pipeline stopped: pending v2.1 gate/seed jobs withdrawn, seed trainings s1/s2 stopped
  (records in withdrawn_table3/); the four running v2.1 real-gate evals finish as reference.
  S1v22 queued (front-dated); chain22: stage-1 → E19 v2.2 real+shuffled → gates.
- Table III ETA shifts by the v2.2 cycle (~+5 h): gate ≈ 17:30, DEV sweeps evening,
  5-seed official runs overnight, table ≈ 19 Sep morning–midday.
- 11:55 E19 v2.2 (GX22ret0 / GX22sht0) training; signature fits 0.130 / 0.133 (r64, 1,500
  iters; v2.2 sweep: 1,500 → .131, 3,000 → .164, r96/3,000 → .118). Stage-1 v2.2 for seeds
  1–4 queued; seeds_chain22 trains gx22_s1..s4 (P1) as each fit passes. ETA: E19 v2.2 ~15:15,
  gates ~17:00, decision ~17:30.
- 15:25 E19 v2.2 landed (gx22_s0 / gx22_shuffled_s0; 752 steps, 0 OOM-skips). Gate queued
  for both (presence_dev 600, captions dev 200, gqa_dev 500, mmmu 300, certify 100, AIS
  zebra→vehicle) + component-activity smoke on gx22_s0 (GXint22). Seeds 1–2 v2.2 training
  (land ~16:05/16:40); seeds 3–4 re-queued at P2 behind the gate. Decision ≈ 17:00.

### 2026-09-18 16:50 — v2.2 gate, first half: mechanism active; two decision-path defects fixed
- Component smoke on gx22_s0: POES pullback active (23,968 positions), ABox gate set 21,904×,
  entities 100% (17.6/img), lift 1.000, cert pairs 289/289 with evidence, S-CRD firing.
- DEV n=600: real presence .902/.888 vs shuffled .893/.877 (+0.9/+1.1); gqa_dev 74.4 vs 73.8;
  MMMU-300 48.7 vs 51.3 (noise). Backbone .923/.916. AIS = 0.00 for both: at α=2 the claim
  shift (≤ ±0.8 logits) never overrides the LM — the ontology was not load-bearing on
  decisions. Fixes: v4.1.4 POES steers text positions only (inference effect small:
  claim AUC .896→.900); v4.1.5 decisive-claim dead zone (α, s₀, δ from DEV); v4.1.6 ABox
  evidence = max(lifted, pooled) — λ ∈ {0, .5, 1} made no difference (.899–.900), so the
  0.944→0.900 drop vs the write-back model was the entity-mean estimator on v2.2's rich T_I.
- Stage-A baseline (no claim shift, text-only inference): presence_dev **.928/.922 > backbone
  .923/.916** — POES/AGCA training alone lifts presence; the α=2 shift had cost 2.6 pts.
  Sweep A (α 4/8 × s₀ × δ) running; seeds 3–4 resumed at P2 under the frozen training recipe;
  seeds 0–2 (visual-steered) will be retrained under it before the official run.

### 2026-09-18 18:00 — v2.2 gate: CHAIR-dev, claim fusion deployment fix, λ grid
- **CHAIR-dev (n=200, `captions --split dev`)**: gx22 real chair_s 0.345 / chair_i 0.170 vs
  backbone 0.385 / 0.193 (objects/caption 2.63). Shuffled CHAIR-dev still running.
- **Certify DEV (n=100)**: real ccr_assertion 0.031 (2179 assertions), shuffled 0.000
  (1994) — the local certificate now passes only where the closure is realised in the
  geometry; shuffled logic realises nothing. Generation-level CCR 0.000 for both (k ≈ 20
  assertions per caption ⇒ p^k).
- **Fused presence, first deployment** (params fitted at λ=0): real .925/.917, shuffled
  .918/.909 — *below* the cross-fitted estimate (.945/.937). Cause found: the fit measured
  the raw LM margin, the deployed processor ran after CRD/S-CRD had modified the logits.
  Fix (67a6da8): fused processor first in the list, S-CRD skips yes/no ids.
- **Fused AIS = 0.00 for both** (λ=0): with ê = max(lift, pooled) the ontology can only
  raise evidence and the pooled lens already answers "animal" on zebra images; the only
  channel that can *lower* evidence after an edit is the conflict term. λ therefore joins
  the DEV fit (grid {0, .5, 1}, `GXDEV_gx22_claim_fusion_lam_s0`):
  λ=0 .9455/.9369, λ=.5 .9436/.9344, λ=1 .9436/.9344 (LM-only .9286/.9139; conflicts in
  6/532 queries). **Decision: λ=1, (a,b,c)=(0.588,3.756,−0.719)** — one DEV query of
  accuracy for a causally open claim path.
- AIS diagnostic now also reports mean ΔP(yes)/Δê per claim kind (7c9fa8e) so sensitivity
  below the flip threshold is visible.
- Queued: fused2 presence_dev + AIS (real, shuffled); sweep B (S-CRD grid, 9 runs, tags B22sc*).
- METHODOLOGY 4.1.5–4.1.7 written (add2d49).

### 2026-09-18 19:50 — two claim-path bugs (v4.1.8, v4.1.9), AIS now targeted, refit
- **v4.1.8 (9ebdf0a)**: deployed claim concept was parsed from the full prompt; the harness
  suffix supplied the last match. Every deployed yes/no claim run before this (stage-A
  shift, dead zone, fused, fused2, all AIS) scored a wrong concept. Found by replaying 25
  DEV queries through the deployed path against the diagnostic's rows: m and ê(λ=0)
  identical, deployed ê(λ=1) an unrelated value; axiom swap itself verified working
  (ê(vehicle) on zebra images 0.05 → 0.94 under `zebra ⊑ vehicle`).
- **v4.1.9 (54b8d70)**: claim parser reused the brake mask, which excludes category roots
  (animal, vehicle, person, food, furniture, …) → hypernym claims and all "person" queries
  bypassed the claim path; AIS dependent claims were unscorable by construction.
- **AIS (fused, v4.1.9)** `GXDEV_ground_gx22_fused4_ais_zebra_s0`: real AIS 1.00 — 1 flip,
  all on dependent claims; mean ΔP(yes) dep_new +0.102, dep_old −0.006, unrelated 0.000
  (n=40 images, 240 claims). Shuffled: 0 flips, ΔP dep_new +0.096, unrelated 0.000. The
  edit is perfectly targeted; magnitude is bounded by the DEV-optimal fit (a≈0.59 on a
  margin of ±8 dominates b≈3.7 on evidence ∈ [−1, 1]). Reported as is.
- **Refit with roots** `GXDEV_gx22_claim_fusion_roots_s0` (n=592): LM-only .9291/.9236;
  λ=0 .9426/.9408, λ=.5 .9426/.9408, λ=1 .9409/.9392. Deployed: λ=1,
  (a,b,c)=(0.589, 3.719, −0.632). fused4 presence real/shuffled running.
- Sweep B first cell: S-CRD off .360/.183 vs on(0.5,2,1) .345/.170, backbone .385/.193.
- Caption DEV runs cost ~2 h each at two per card; held 9 low-value cells
  (`queue/hold_sweeps/`). Seeds 0–2 retrains queued (out `gx22_s{0,1,2}_ret`), take cards
  5/8 when seeds 3/4 finish (~20:40/21:00).

### 2026-09-18 20:35 — gate (a) failure diagnosed: control too weak + broken hierarchy; v2.3 chain
- **Fused claim rule deployed correctly** (`GXDEV_ground_gx22_fused4_dev_presence_dev_n600_s0`):
  real .945/.943 vs backbone .923/.916; but shuffled (old control) .947/.945 → gate (a) FAIL.
- **Root cause 1 — the E07 control never touched the logic.** `ontology_mode=shuffled`
  permuted concept↔geometry only; ABox lift, conflicts, S-CRD, fusion, certificate
  closures and AIS all read the real T-Box. v4.2.0 (17c4c19): consistently shuffled
  ontology (geometry rows + axioms relabelled with one permutation, train and load).
  Re-evaluated the v2.2 shuffled checkpoint under it: presence .933/.928 → real beats
  shuffled by +1.2/+1.5 at seed 0; the ontology-blind pooled lens evidence carries the
  rest of the gain over the backbone. Remaining shuffled-L cells (hyper, CHAIR-dev,
  certify, AIS) queued.
- **Root cause 2 — the T-Box hierarchy was wrong for the visual vocabulary.**
  `tbox_visual_check.py` (gold = COCO supercategories): v2.2 entails the right category for
  31.7% of COCO objects. v2.3c (eade123, 54f96e6): 34/39 on the five WordNet-natural
  hypernyms; EL⊥ reasoner 0 disagreements/0 unsat; 19 sortal-disjointness pairs dropped by
  validate() to admit multi-parent nodes. Details in METHODOLOGY 4.2.1.
- **POES is inert on claims**: presence-dev η=0 .945/.944 = η=1 .945/.943 (sweep C).
- New DEV benchmark `presence_dev_hyper` (six category-level claims, external gold,
  HARNESS_CHANGELOG 2026-09-18); references for backbone / real / shuffled-L running.
- v2.3 chain launched (`v23_chain.sh`): stage-1 (40k) → grounding_v23 + router v23
  calibration → stage-2 real + shuffled (consistent control) → fusion refit → gate (presence,
  hyper, AIS, certify, CHAIR-dev) for both. Seeds 0–2 v2.2 retrains held
  (`queue/hold_retrain/`) — superseded by v2.3 if the gate passes.

### 2026-09-18 21:40 — v2.3 stage-1 passed after a longer schedule; pruning protects benchmark chains
- Stage-1 on v2.3c at 40k steps: fidelity 0.931 (sub .947, disj .998, role .863) → hard-gate
  FAIL (multi-parent T-Box has more edges and roles than v2.2's tree; the curve was still
  rising). 100k steps: 0.954 (sub .955, disj 1.0, role .935) → PASS. Cost: 25 min.
- Stage-1 pruning (5% worst-realised per family) had removed 9 edges on benchmark chains
  (wheeled vehicle ⊑ vehicle, dog ⊑ canine, edible fruit ⊑ produce, …): visual recall on the
  pruned T-Box fell 0.617 → 0.50. Fix (187a266): pruning never removes a subsumption edge
  whose child lies on a protected ancestor chain; `scripts/reprune_geometry.py` re-pruned the
  saved geometry (fidelity 0.954, 90 chain edges kept, recall back to 0.617 = 34/39).
- Router v2.3 calibration (zero-shot lens, layer 27): DEV AUC 0.953 (v2.2: 0.952).
- Stage-2 real (`gx23_s0`) and consistently shuffled (`gx23_shuffled_s0`, v4.2.0) training on
  cards 6/8 from 21:35 (~3.4 h each); `v23_chain2.sh` then refits fusion on DEV and submits
  the gate (presence, hyper, AIS, certify, CHAIR-dev) for both.
- Shuffled-L AIS on v2.2: fails by construction (`animal` is not an ancestor of `zebra`
  under the relabelled logic) — the intervention is only defined on the real ontology.
- Sweep C (presence-dev): η×{0, .5, 1, 2, 4} → .945/.950/.945/.945/.943 — POES inert on
  claims; τ_e=0.5 .945. Sweep B (CHAIR-dev): S-CRD off .360/.183; (0.5,2,1) .345/.170;
  (0.3,2,1) .315/.156; (0.7,2,1) .330/.161. Remaining cells held until the v2.3 gate is placed.
- 23:35 v2.2 cells: shuffled-L CHAIR-dev .360/.187 vs real .345/.170 (backbone .385/.193) —
  under the consistent control real also wins on captions. Sweep C POES-off captions
  (η×0): .295/.151 vs η×1 .345/.170 — steering HURTS open generation at seed 0 (n=200);
  AGCA λ∈{0,1,2} presence .945/.945/.943 (inert). v2.3 gate gets POES-off caption cells
  (real, shuffled) and a τ=0.3 S-CRD cell to decide the frozen inference config.

## Session 2026-09-19 (/goal: backbone-matched comparison, best on all metrics)
- Phase 0: tree clean apart from the intentional deletions; queue 8 running / 2 pending; GPUs
  5–8 ours at ~37 GB each (two evals per card), GPU 9 foreign.
- ADR-006 (503d161): Table III block A = methods on Qwen2.5-VL-7B (VCD, OPERA, SPIN,
  MR-MKG, KG/Ontology-RAG, post-hoc verifier, GROUND — all wrap `VLM("qwen2_5_vl_7b")`),
  same benchmark files, harness, seeds; block B = other backbones, reference only.
- Previous-code dump (`~/GROUND_project_complete_code.txt`, June 2026 v1) reviewed: its only
  measured gains came from visual-evidence terms (evidence-grounded CRD +1.5 POPE-adv;
  stacked +3.0 F1); ontology prior inert; clean-vs-noised contrast = VCD, which hurts CHAIR
  here (37.6 vs 33.4) → not ported. Consistent with GROUND-X's ABox evidence being the
  active ingredient and the ontology acting through lift/conflicts/certification.
- v2.3 gate, first cells (seed 0, DEV): presence real .943/.941 vs consistently shuffled
  .930/.924 (backbone .923/.916) → real > shuffled +1.3/+1.7. AIS real: targeted (unrelated
  Δ=0), evidence-level Δ −0.22 / +0.18 on the removed / new parent, answer-level tiny (fusion
  weights evidence 1.68 on v2.3). Hyper, certify, CHAIR-dev pending.
- Queued (P2, after the gate): frozen-config caption cells on gx23_s0 with POES off —
  S-CRD (0.5,4,1), (0.5,8,1), (0.7,4,1), (0.3,4,1), plus presence with POES off.
- Matched-block deficits (v3.5, 5 seeds): POPE-rand −1.5 vs KG-RAG; CHAIR −16.3/−4.6 vs
  OPERA; AMBER −0.8 vs MR-MKG. Leads: POPE-adv, MMHal. POPE-pop tie.
- 02:05 Comparison paper = SPIN (Sarkar et al., arXiv:2505.16411v2; our row [18]). Same
  problem (object hallucination in LVLMs), training-free head suppression; reports
  Qwen2.5-VL-7B in App. Tables 12/13 (CHAIR greedy 500 COCO-val: base 34.8/7.9/F1 75.7 →
  SPIN 28.6/7.0/74.0; multi-turn POPE base 81.6/77.8 → 83.0/79.8; MMMU 49.9 = 49.9).
  Numbers are not transferable across harnesses (their CHAIR_i 7.9 vs our backbone 16.8:
  different prompt/length/protocol), so SPIN is RE-RUN in our harness at its paper settings
  (8dd97cb): POPE n=1000, CHAIR n=500, AMBER d/g, MMHal, 5 seeds (E03, P1). Fills the
  Table III TBD row. Their LLaVA/MiniGPT-4/Shikra/Qwen-VL rows are other backbones →
  block B / generality only; MME and GPT-4o-judged captions are outside our suite.
- 02:00 **v2.3 gate (seed 0, DEV, consistent control)**: presence real .943/.941 vs shuffled
  .930/.924 (backbone .923/.916) → PASS (a). Hyper: real .927/.899, shuffled .925/.895,
  backbone .928/.896 → the corrected hierarchy adds nothing on category claims (LM already
  strong; fusion weights evidence 1.68) — reported as is. AIS: targeted (unrelated Δ=0),
  evidence-level −0.22/+0.18, answer-level +0.008. Certify/CHAIR-dev cells re-queued at the
  frozen config. Decision: scale on v2.3 now (user: Tables III–V today): stage-1 seeds 1–4
  (100k) running → stage-2 seeds 1–4 (`seeds23_chain.sh`) → per-seed fan-out
  (`evals23_fanout.sh`, exp E19, key `ground_gx23`): phase A = POPE, AMBER-d, Table IV ×6,
  certify, concept-F1, calibration ×3 (frozen: fusion λ=1 (0.580,1.675,0.136), POES off);
  phase B = captions, AMBER-g, MMHal after the S-CRD DEV cells choose `frozen_v23_B.env`.
  DEV check queued: fusion on/off on gqa_dev (decides whether the claim rule stays on for
  non-presence yes/no questions in Table IV). SPIN 5-seed runs queued at P2.
- 04:35 **Frozen inference config (Table III–V, all seeds)**: `GROUND_GROUNDING_DIR=grounding_v23`,
  router v2.3 (zero-shot lens, τ_e from calibration), fusion λ=1 (a,b,c)=(0.580,1.675,0.136),
  `GROUND_CLAIM=0,1,0.5`, POES off at inference (`GROUND_POES_ETA=0`; inert on claims, harmful
  on captions), S-CRD (τ,γ_v,γ_O)=(0.3,2,1). DEV basis (gx23_s0, captions dev n=200, POES off):
  τ=0.5 .335/.169, τ=0.3 .325/.170 (backbone .385/.193); v2.2 sweep also preferred τ=0.3.
  γ_v=4 cell still running as a hedge: if it wins clearly, every seed's phase B is re-run under
  it (no mixed configs). Table IV claim-fusion setting pending the gqa_dev on/off pair.
- 05:25 First official seed-0 cell (E19, POPE n=1000): F1 rand 91.9 / pop 86.8 / adv 86.0
  (v3.5 5-seed 88.5/86.9/87.7). Random +3.4 over the best matched baseline, adversarial −1.7:
  the fusion rule only ever saw random/popular-style DEV negatives. Added `presence_dev_adv`
  (POPE-adversarial recipe on COCO-TRAIN DEV images, HARNESS_CHANGELOG) and refit the rule
  on the union (`GXfuse23adv`). Fusion-dependent seed-0 cells held until the refit lands; the
  frozen config is then re-written once for ALL seeds (no mixing); POPE seed 0 re-runs.
  GPU co-tenancy (user's other projects on cards 5/6/8) stalled seeds 2 and 3 (OOM skips);
  both re-queued; seeds 2–4 wait for a card under 14 GB.
- 06:30 **Final fusion rule (supersedes the 04:35 entry)**: refit on presence_dev ∪ presence_dev_adv
  (n=1200; `GXDEV_gx23_claim_fusion_adv_s0`): LM-only .928/.922; fused λ=1 .931/.927,
  (a,b,c)=(0.535,0.875,0.077) — evidence weight halves once adversarial negatives are in the
  fit. Frozen for ALL seeds: `GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5
  GROUND_POES_ETA=0 GROUND_SCRD=0.3,2,1`, router v2.3, grounding_v23, claim path on
  existence questions only (v4.2.2). Seed-0 runs made under the interim rule (POPE, A-OKVQA,
  partial AMBER-d/captions) moved to `E19/_superseded_fusion_randneg/` (not edited) and
  re-run; MMHal seed 0 re-run after its interim run finishes. Co-tenant jobs stopped by the
  user 05:45 → seeds 2, 4 training from 05:47/05:49; seed 3 starts when seed 1 saves.

### 2026-09-19 23:55 — Table IV final; POPE 5-seed statistics
- **Table IV complete (5 seeds)**: GROUND-X within 0.33 pp of the backbone on all six sets
  (reasoning preserved; only MMMU +0.33 nominally p=.03, not surviving Holm). Loses to MR-MKG
  on OK-VQA −3.8, GQA −3.5, ScienceQA −5.4, MuSLR −7.1 (knowledge retrieval; architectural
  limitation, reported). `docs/TABLE4_ANALYSIS.md` (48c80ce).
- **POPE 5-seed, pooled accuracy** (`reports/analysis_gx23/pope__vs_*.json`): GROUND-X
  89.12±0.55 vs backbone 87.58 (+1.54, CI [+1.06,+2.06], p<1e-4), VCD 88.46 (+0.66,
  [+0.12,+1.20], p=.010), OPERA 87.96 (+1.16), MR-MKG 88.40 (+0.72, p=.005), KG-RAG 87.42
  (+1.70), post-hoc 87.58 (+1.54). Per-split F1 in the rendered table.
- Remaining for Table III/V: AMBER-d s3 (~00:30), captions s4 (~03:00); SPIN row (22 cells)
  behind them (~04:00). Finalisation driver `scripts/table3_final.sh` ready (24a9624).

### 2026-09-20 01:45 — Tables III, IV, V: GROUND rows final (5 seeds)
- All 65 GROUND-X cells (E19) + 15 calibration runs landed. Table III GROUND-X: POPE-rand
  89.4±1.7 / pop 88.2±1.1 / adv 87.7±2.3, CHAIR 32.4±2.6 / 16.6±1.1, AMBER 88.9±0.5, MMHal
  4.0±0.1. Leads (matched block): POPE-pop (+1.1 vs MR-MKG), POPE-adv (+0.1 vs VCD, tie),
  AMBER (+0.7 vs MR-MKG), MMHal (+0.2 vs KG-RAG); pooled POPE accuracy beats every baseline
  with CIs > 0. Losses: CHAIR vs OPERA (+14.8 / +4.3, decisive), POPE-rand vs KG-RAG (−0.6,
  inside std). Table V: OCR-in 43.7 (backbone 30.9), CCR_assertion 1.9%, OVC 1.1, ECE .071.
  `docs/TABLE3_FINAL_ANALYSIS.md`, `docs/TABLE4_ANALYSIS.md`.
- Table V renderer now shows assertion-level CCR (ADR-005) with legacy fallback (d179fd2).
- SPIN baseline: 6/25 cells landed; AMBER-d cells re-queued at the paper's POPE-task settings
  (layers 1–20, α=0.001) because the CHAIR settings gave a near-chance "no" bias (acc 51.7)
  on a yes/no task; the CHAIR-setting AMBER-d runs are relocated (not edited) to
  `E03/_superseded_spin_chairsettings/`. Final `scripts/table3_final.sh` run when SPIN lands.

### 2026-09-20 05:30 — SPIN baseline row retired: attention port was non-causal
- SPIN cells at paper settings produced POPE F1 74.4/74.0/72.9, CHAIR_s 3.1 / CHAIR_i 37.3,
  0.06 objects per caption; captions read "You are ```python ```python …". Root cause: for a
  custom attention name transformers passes no mask on an unpadded sequence (the callee is
  expected to be causal); the port's SDPA prefill path ran without `is_causal`, so prefill
  attended to the future. Fix 3c4c701 builds the explicit causal mask. All 23 SPIN result
  dirs moved to `E03/_superseded_spin_broken_attn/` (README inside, never cited); Table III
  SPIN row reads TBD until re-run. Sanity check `SPINchk2` (routed=1.0 must equal the
  backbone on POPE n=100; 20-caption smoke) queued; full SPIN row (Tables III, IV, V
  calibration: 70 cells) re-queued only if it passes.
- 05:35 SPINchk2 PASSED: routed=1.0 reproduces the backbone exactly on POPE n=100
  (acc .800, F1 .667/.947/.774 identical); 20-caption smoke readable (2.4 objects/caption).
  Full SPIN row re-queued at the paper's per-task settings: yes/no tasks (POPE, AMBER-d)
  layers 1–20 α=0.001; generative/QA (CHAIR, AMBER-g, MMHal, Table IV, calibration) layers
  1–16 α=0 — 70 cells, E03/E04/CAL, ≈ 8–9 h at one heavy cell per card.
- 07:25 SPIN row progress: T3 7/25, T4 6/30, CAL 0/15 (calibrate.py now accepts spin, 88a5d50).
  GPU 5 taken by a foreign job (ycyoon, 17.5 GB) → SPIN (heavy, needs an empty card) runs on
  three cards; row ETA ≈ 19:00. GROUND rows of Tables III–V are final and verified (0 errors).

### 2026-09-20 13:05 — Tables III, IV, V COMPLETE (all rows, 5 seeds, backbone-matched)
- SPIN row (verified port, paper per-task settings): POPE 86.9/85.7/86.4, CHAIR 23.6/14.7,
  AMBER 86.7, MMHal 3.2; Table IV 88.5/61.8/58.8/88.1/52.7/59.0; Table V OCR-in 47.2, ECE .072.
- Final matched-block standing of GROUND-X: leads POPE-pop (+1.1 vs MR-MKG), POPE-adv (+0.1 vs
  VCD, tie), AMBER F1 (+0.7 vs MR-MKG), MMHal (+0.2 vs KG-RAG); pooled POPE accuracy beats
  every baseline with CIs > 0. Losses: CHAIR_s/CHAIR_i (OPERA 17.6/12.3, SPIN 23.6/14.7,
  post-hoc, KG-RAG all ahead), POPE-rand (KG-RAG +0.6, inside std). Table IV: = backbone;
  MR-MKG leads knowledge sets. verify_results: 0 errors. Docs: TABLE3_FINAL_ANALYSIS.md,
  TABLE4_ANALYSIS.md; RESULTS.md re-rendered; `scripts/table3_final.sh` numeric sections in
  `reports/analysis_gx23/`.

## Session 2026-09-21 (/goal: remaining tables — controls, ablations, cost, generality)
- Phase 0: queue empty, GPUs 5–8 free (9 foreign). Tables III–V closed (E03/E04/E05 DONE).
- E07 controls: consistently-shuffled ontology (v4.2.0) seeds 1–3 training (gx23_shuffled_s1-3),
  seed 4 held for the first freed card; random-geometry control via `GROUND_ONTOLOGY_MODE=random`
  at load (new loader override) on gx23_s0-4: POPE, AMBER-d, certify, MMHal queued (E07).
- E21 ablations (inference-time, seeds 0–2, exp E21): no fusion (LM-only claims), POES on
  (η×1), AGCA off (λ=0) on POPE; no-fusion on AMBER-d. CHAIR-based cells (no S-CRD, controls)
  follow when cards free (7 h each). E11 cost profile for ground_gx23 queued.
- Plan after these: E12 ontology-scale (stage-1 only), E08 geometry ablations, E06 backbone
  generality (needs per-backbone lens layer + stage-2; largest remaining item), figures,
  Results/Discussion/Limitations text, REPRODUCE.md.
- 00:40 Launched: E12 scale bench; E08 stage-1 variants ×3 seeds on v2.3c; E09 subsets built
  (`ontology_v23c/e09/`, cov25/50/75, cor10/20) + stage-1 ×3 seeds; LLaVA-1.5 GROUND-X
  groundwork (visual-grid inference without grid_thw, `lens_calibrate --backbone`) + lens
  layer sweep L16/20/24/28 on DEV. Renderers for Tables VIII/IX repointed to *v23 names.
  Queue: 3 shuffled-control trainings + 66 cells.
- 01:15 Table XII (E12) complete: rank-64 kernel 0.14–0.28 ms / ≤0.1 GB at 1k–100k concepts;
  dense OOM ≥10k; sparse top-m 40–48 ms / 3.9 GB. Random-geometry control POPE s0 = 0.888 =
  real (geometry-dependent modules carry no POPE gain; the consistently shuffled control is the
  decisive one). Shuffled trainings sh1–3 clean at step 100+.
- 03:20 Armed: `shuffled_fanout.sh` (per-seed E07 shuffled-control cells: POPE, AMBER-d,
  certify, MMHal, GQA, MMMU under the frozen GROUND-X config; seed 0 submitted, 1–4 on
  checkpoint arrival) and `release_sh4.sh` (seed-4 shuffled training onto the first freed card).
  Trainings sh1–3 at step ~680/740, 0 OOM skips.
- 06:20 Queue reordered: random-geometry control AMBER-d/MMHal/certify cells (heavy, least
  informative — identical to real on the claim path by construction: POPE s0 .888 = real, AMBER-d
  s0 88.5 = real) demoted to P3/back; LLaVA lens sweep, E11 cost profile, shuffled-control cells,
  POPE ablations, then E08/E09 stage-1 moved to the front. Shuffled seed-4 training in progress.
- 08:45 Random-geometry control was a no-op: `RNDchk` showed cfg_mode=random yet manifold
  centres bit-identical to the saved state — the OMP/AGCA state dicts embed the manifold and
  `load_state_dict` restored the trained centres after `_apply_ontology_mode`. Fix 5c6c3e4:
  `_randomize_geometry()` re-applied after all module loads; `RNDchk2` queued. The 11 landed
  random cells (identical to real) will be relocated as superseded and re-run. Manifests now
  record `ground_env` (f6c593c) so such configurations are provable from artifacts.
  Shuffled control so far: POPE s2 .888 vs real .898 (F1 pop −2.8, rand −0.9, adv −0.6);
  MMMU ≈ real. No-fusion ablation POPE s1: .873 vs real .885.
- 09:15 RNDchk2 PASSED (max|Δ| centres 3.07 vs saved). 12 no-op random cells relocated to
  `E07/_superseded_random_noop/` (README, never cited); random control re-queued at P2/back
  (POPE, certify, AMBER-d, MMHal × 5 seeds, key ground_gx23_random). Queue: 80 pending.
- 10:40 Interim Table VII rendered (7402ba9): no-fusion −2.2 pp POPE acc (2 seeds); POES on /
  AGCA off inert; consistent-shuffled −1.8 pp POPE acc, CCR_assert 0.1% vs 1.9%, GQA/MMMU
  unchanged. Queued (P2): no-S-CRD caption ablation seeds 0–2; shuffled CHAIR seeds 0–4.
- 11:05 Armed `llava_chain.sh` (best lens layer by DEV AUC → 5 LLaVA stage-2 trainings →
  fusion refit on llava_gx23_s0 → Table VI cells: POPE, CHAIR, GQA, MMMU) and
  `e08e09_chain.sh` (per variant: stage-1 gate → stage-2 seed 0 → POPE/GQA/certify + MuSLR/
  MMMU/captions at P2; gate failures reported, not retried). Table VII renderer rewritten for
  the v2.3 ablations/controls (7402ba9); legacy rows kept as a reference block.
- 12:05 **E11 cost (measured)**: GROUND-X prefill 437 ms vs backbone 197; decode 122.6 ms/token
  vs 25.1 (VCD 50.0, post-hoc 36.4) → 4.9× per token; peak 17.0 GB vs 15.6. The
  "cheaper than contrastive decoding" framing in the draft was wrong and is corrected
  (71dfaab). `added_params` had counted the frozen backbone (8.3 B); fixed to modules only;
  the first profile relocated (`E11/_superseded_paramcount/`) and re-run. Attribution
  profiles queued: S-CRD off; S-CRD off + AGCA λ=0. Table XI now has GROUND-X rows.
- 13:10 Throughput fix (00faf65): GROUND eval wrapper now calls `torch.cuda.empty_cache()`
  after each generation; native-resolution AMBER inputs had let the allocator reserve ~41 GB,
  serialising the queue to one cell per card. Memory only, outputs unchanged; new cells
  co-place two per card. LLaVA lens: L28 AUC .936, L24 .921 (L16/L20 pending).
- 14:35 E11 attribution: full 120 ms/tok, S-CRD off 114, S-CRD+AGCA off 113 (backbone 25) →
  the ~88 ms/tok remainder is per-step OMP routing/projection (8 layers, computed even with
  η=0) and/or bucketed CRD. Queued: profiles with `GROUND_EVAL_DISABLE=crd` and `crd,omp`;
  DEV presence/captions with the same switches to see whether they change outputs.
- 15:20 E07 interim (partial seeds, `reports/stats/e07/interim_real_vs_shuffled_seeds_partial.json`):
  POPE real vs consistently-shuffled Δ≈+2 pp, paired-bootstrap CI clear of zero (Holm p≈0,
  d=1.8, 4 seeds paired); GQA / MMMU Δ≈0 (control leaves non-hallucination tasks alone, as
  designed). Final stats at 5 seeds after `C7sp4` lands. `analyze.py` handles only
  accuracy-keyed benchmarks; AMBER/CHAIR control deltas will be reported seed-level.
- 15:35 Queued full-config DEV reference cells (`DXfullpres`, `DXfullcap`, method
  `ground_gx23_full_dev`) so the CRD/OMP switch checks compare predictions like-for-like
  (older DEV runs predate `ground_env` manifests; identical outputs = switch is inert).
- 16:05 `GROUND_EVAL_DISABLE=omp` had removed the OMP module, whose router anchor feeds the
  evidence lens → every generation crashed; the captions DEV cell was scored as CHAIR 0.0 on
  200 empty strings (relocated, `_superseded_omp_switch_broken/`). Fixes: the switch now skips
  the OMP hook body and keeps the module; captions harness gets the R6 empty-generation guard
  (HARNESS_CHANGELOG; no existing cell affected). CRD-only profile landed: 116 ms/tok (full
  120) → CRD is not the cost; the CRD+OMP profile and both DEV checks re-queued.
- 16:40 **Cost root cause**: deployed config = POES pullback with η×0, and each of the 8 OMP
  hooks still ran the autograd pullback gradient per decode step (CRD off: 116 vs 120 ms/tok
  → CRD is not the cost). Added `OMP.forward_identity` (η=0 ⇒ h unchanged, P(h) kept; test
  `tests/test_omp_fastpath.py` asserts equality with the full forward), METHODOLOGY 4.2.3,
  opt-in via `GROUND_OMP_FASTPATH=1`. Queued: DEV presence/captions with the fast path
  (`ground_gx23_fast_dev`) to diff against `ground_gx23_full_dev`, and the E11 profile
  (`ground_gx23_fastpath`). Becomes default only if predictions are identical.
- 16:40 Loader audit: AGCA signatures were loaded only inside the POES-η≠1 branch → the
  POES-on ablation (η×1) ran with random signatures. Fixed (loaded with AGCA); the three
  E21 POES-on POPE cells relocated (`E21/_superseded_signatures_unloaded/`) and re-queued.
  Deployed v2.3 cells (η×0) unaffected.
- 16:55 Table XI had OPERA/SPIN cost rows TBD: profiler gained both loaders (additive,
  HARNESS_CHANGELOG); 3 repeats each queued at P2 (heavy: empty card).
- 17:35 E11 attribution closed: CRD off 116 ms/tok; CRD + OMP hooks off **29 ms/tok**
  (prefill 329; backbone 25/197) → the 8 per-step OMP hooks are the whole overhead. DEV
  presence (n=600, seed 0): predictions identical (0/600 differ) with CRD off and with
  CRD+OMP hooks off — existence answers are decided by claim fusion alone. Captions diff
  pending (S-CRD entity scope reads OMP assertions). LLaVA lens: L16 .753, L24 .921, L28 .936
  (L20 pending; chain picks the max).
- 18:05 Fast path level 1 landed: 63 ms/tok (prefill 399) vs 120 full, presence predictions
  identical (0/600). Hooks-off floor is 29 → the rest is the seven upstream OMP hooks, whose
  side-effects are write-only at η=0 (audited: no reader of last_top1/last_x/last_gate;
  pending_assert is final-layer only). Added level 2 (`GROUND_OMP_FASTPATH=2`: final OMP
  layer only); DEV presence/captions + profile queued (`ground_gx23_fast2_dev`,
  `ground_gx23_fastpath2`). LLaVA lens sweep: L16 .753, L20 .882, L24 .921, **L28 .936** →
  chain launched the 5 LLaVA stage-2 trainings (`LLgx23s0` running).
- 19:30 **Fast path level 1 verified and made default**: DEV presence 600/600 and captions
  200/200 predictions identical to the full path (`reports/stats/e11/`); cost 63 ms/tok,
  prefill 399 (was 120/443). Table XI GROUND-X row now = deployed (fast) path; the old
  measurement is kept as "pre-4.2.3 path". Level 2 identical on presence (600/600),
  captions at 150/200. CRD+OMP-hooks-off differs on 200/200 captions (S-CRD entity scope
  reads the assertions) → those hooks are needed for captions; only the zero-step gradient
  and (level 2) the upstream layers are dead computation.
- 19:45 Queued fast-path profile repeats r2/r3 (baselines have 3 repeats each).
- 20:05 Fast path level 2 verified on captions too (200/200 identical; `reports/stats/e11/
  fastpath2_vs_full_*.json`). Default stays at level 1 until the level-2 profile lands (idle
  card needed; stage-1 trainings now hold the cards), then both flip together with the
  Table XI deployed row. CRD off changes 200/200 captions (bucketed CRD is live in captions).
- 20:05 E08 stage-1 (seed 1): single_space and fixed_curvature reach fidelity .9596 = the
  reference geometry_v23_s1 exactly — expected, not a bug: fidelity (METHODOLOGY §7) is a
  box-only measure (containment / emptiness / translated containment) and the box parameters
  receive identical gradients; these two variants separate only downstream (cone energy in
  OMP, certificate). box_only: fid .784 (roles .035 — no cones/roles trained) → gate FAILED.
  v1_product_disj: loss inf at step 0 → NaN from step 400, fidelity 0 → gate FAILED (the v1
  product-form disjointness is numerically dead at d=128, overflow here vs underflow in fp16;
  the R6 finding reproduced as a table row). Gate failures are reported, not retried.
- 20:40 E08 cone_only s1: fidelity .314 (sub .025, roles .984) → gate FAILED. Note for the
  table caption: the fidelity gate (§7) is a box-containment measure, so a geometry that
  trains no boxes cannot pass it — the cone-only row reports the gate outcome, not a
  downstream number, and the text must say why. v1_product_disj s0 also diverged (NaN).
- 22:10 All 30 E08/E09 stage-1 geometries landed. Gates: full/single_space/fixed_curvature
  .957 (3 seeds each, identical by construction — box-only fidelity), cov25/50/75 .999/.992/
  .979, cor10/20 .960/.957 pass; box_only .784, cone_only .310, v1_product_disj 0.000 FAIL
  (3/3 seeds each). Seven stage-2 retrains queued by the chain (S2e08v23_*, S2e09v23_*)
  behind the LLaVA trainings (s0–s2 running). Table IX "full" row re-pointed at geometry_v23
  + ground_gx23 (was the legacy geometry_s0 / ground_no_lora pairing; render-only fix).
- 22:10 **E07 POPE final (5 seeds paired, 5,000 examples)**: real 89.1 vs consistently
  shuffled 87.5 → Δ +1.6 pp, bootstrap CI [+1.1, +2.1], Holm p < 1e-4, d = 1.77
  (`reports/stats/e07/real_vs_shuffled_pope_5seeds.json`).
- 23:15 LLaVA-1.5 GROUND-X seed 0: lens L28 (AUC .936), stage-2 done, claim fusion refit on
  DEV (presence_dev ∪ presence_dev_adv, n=1200, λ=1 as deployed): LM-only acc .869 / F1 .852 →
  fused .888 / .882 (evidence-only .833); fit (a,b,c) = (0.713, 1.516, 0.004) frozen for all
  LLaVA cells (`frozen_llava.env`). Table VI cells submitted for seed 0 (POPE, CHAIR, GQA, MMMU);
  seeds 1–3 training, seed 4 queued.
- 00:20 Table VII controls at 5 seeds (POPE/AMBER/GQA/MMMU/CCR): shuffled 87.5 POPE acc vs
  real 89.1 (Δ +1.6, CI [+1.1,+2.1], Holm p<1e-4, d 1.77); AMBER 87.3 vs 88.9; CCR 0.0% vs
  1.9%; GQA/MMMU unchanged (CIs straddle 0). POES-on re-runs (signatures fixed) 89.3/88.0
  (3 seeds) — still inert. RESULTS_DRAFT §5.5 rewritten from these rows
  (`reports/stats/e07/real_vs_shuffled_acc_benchmarks.json`). Pending for the table: no-S-CRD
  captions, shuffled CHAIR (5), random-geometry control (12 cells, P3).
- 00:55 **Fast path level 2 default** (METHODOLOGY 4.2.3): profile 37.7 ms/token, prefill
  339 ms, 1.57× backbone wall-clock (level 1: 62.7 / 399 / 2.58×, repeats r2/r3 agree; old
  path 120.5 / 443 / 4.90×). Outputs identical on DEV (presence 600/600, captions 200/200).
  Table XI deployed row = level 2; level 1 and old path kept as rows; Results cost paragraph
  updated; level-2 repeats r2/r3 queued. LLaVA: seeds 0–2 trained, s3 done, s4 training;
  Table VI cells submitted for seeds 0–3. E08/E09: first two stage-2 retrains running.
- 03:50 **LLaVA GROUND cells 60× slower than plain LLaVA** (13 s/POPE question). cProfile:
  `SpanCRD` → `ImageABox.e_hat` called ~29k×/step (LLaVA tokenizer first-token buckets are
  huge), each a separate column top-k on GPU → 42 s/step. Fix: per-image cached batched
  top-k (identical values, exact on 2,000 concepts; DEV diff cells queued `DXaboxpres`/
  `DXaboxcap`). Level-2 profile repeats re-queued under the new code (r1–r3; the earlier
  bare-name profile will be relocated once they land so one row mixes no code versions).
- 03:50 **Protocol fix**: the LLaVA chain had applied config B (S-CRD) to QA cells; Qwen QA
  cells use config A (no S-CRD). LLaVA POPE s0 (acc .865, S-CRD on) and the partial GQA s0
  relocated (`E06/_superseded_scrd_on_qa/`); all LLaVA POPE/GQA/MMMU cells re-queued under A
  (`frozen_llava_A.env`); captions stay under B. Chain stopped; a follower submits seed-4
  cells with the right envs when its training lands.
- 04:50 ABox cache: DEV presence 600/600 identical (captions diff running). Level-2 repeats
  under final code: 38/339, 38/337, 38/338 ms/tok / prefill; pre-cache profile relocated
  (`E11/_superseded_prevectorised_scrd/`). LLaVA captions s1 landed; E08 single_space
  stage-2 landed (cells queued); 2/7 retrains done.
- 05:30 Table VI re-pointed at the v2.3 keys (legacy v2 rows kept as a reference block).
  LLaVA-1.5 + GROUND-X seed 0 (config A), paired with the base on the same seed: POPE acc
  .858 → .865, adv F1 .783 → .807, random F1 .897 → .936; captions s1–s3 CHAIR_s 48.2/49.4/
  47.8 vs base 49.1±1.3. Remaining LLaVA cells (POPE s1–4, GQA/MMMU s0–4, captions s0/s4)
  queued under the right configs. (The S-CRD-on POPE s0 run, relocated, is identical on all
  splits — S-CRD never touches the first yes/no token — but the protocol is config A.)
- 05:55 ABox cache verified: DEV captions 200/200 and presence 600/600 identical
  (`reports/stats/e11/aboxcache_vs_full_*.json`). Two stage-2 retrains (E08 fixed_curvature,
  E09 cov50) aborted on the R6 OOM-cascade guard at steps ~2.8k/3.2k with no queue
  co-placement on their cards (daemon log) — external memory pressure; re-queued (P1).
- 06:00 **Capacity**: four `tahir_Ont-code` processes (the user's other project, 20–26 GB
  each) hold GPUs 5–8 since ~04:00 — they caused the two retrain OOMs and, while they run,
  no stage-2 training (needs <14 GB used) and no cost profile (needs an idle card) can
  start; evals run one per card. Not touched (not this project's jobs); user notified.
  Remaining trainings (5 E08/E09 retrains) and profiles (OPERA/SPIN) resume when cards free.
- 07:30 Third retrain OOM (E09 cov75, step ~330: a card looked free at launch, an Ont-code
  process then joined). All five remaining stage-2 retrains parked in `queue/hold_stage2/`
  (fixed_curvature, cov50, cov75 to resubmit; cor10, cor20 pending jsons moved) until GPUs
  5–8 carry no other-project processes; evals keep flowing. Partial cov75 checkpoint dir
  removed (no modules written).
- 10:05 Table VI LLaVA-1.5 rows at 5 seeds (captions s4 running): +GROUND-X POPE-adv F1 82.7
  vs 81.9, acc +0.4 pp (paired CI [−0.4, +1.3], ns); CHAIR 48.8 vs 49.1 (4); GQA 58.5 vs 59.0
  (Δ −0.5, CI [−0.9, −0.1], Holm p .99); MMMU 35.8 vs 36.1 (ns). Reported as measured in
  RESULTS_DRAFT §5.6 (`reports/stats/e06/llava_groundx_vs_base.json`). `analyze.py` now
  accepts comma-separated exp dirs and keeps one run per seed (analysis code; additive).
- 10:35 Table VI complete (LLaVA 20/20). First E08/E09 downstream cells (seed 0, stage-2
  retrained per variant): single_space (no cones) POPE-adv F1 85.6 / GQA 57.9; cov25 (25%
  T-Box coverage) POPE-adv F1 82.9 / GQA 57.9 vs full 87.7 / 60.1 (5-seed means; seed-0 full
  values logged above). Shuffled CHAIR s0–s4, no-S-CRD s1–s2 and the first random-control
  cell are running; 4 Ont-code processes remain on the cards; retrains still parked.
- 10:45 Correction to 10:35: paired at seed 0, single_space = full on POPE (adv F1 85.6 =
  85.6; acc .889 vs .888) — the cone factor is inert for existence QA, as its identical
  box-only fidelity already implied; cov25 s0 82.9 vs full s0 85.6 (−2.7 adv F1). Tables
  VIII/IX now print the full row at seed 0 (paired with the variants) and the 5-seed mean.
- 11:35 **Table XI complete**: OPERA 66.1 ms/tok / prefill 852 / 1.47× wall (3 repeats,
  identical to ±1), SPIN 28.9 / 201 / 1.03×; GROUND-X deployed 37.9 / 338 / 1.58×. Table VII
  ablations complete: w/o S-CRD CHAIR_s 33.9 vs 32.4 (3 seeds). Random-geometry control
  cells started landing (certify s1: CCR 0.0). Results §5.4/§5.5 updated from these rows.
- 12:35 Shuffled control complete: CHAIR_s 33.3 vs 32.4 (5 seeds). Random-geometry control
  (geometry destroyed at load on the REAL checkpoint; symbolic T-Box kept): POPE acc 89.1
  (2 seeds) = full 89.1, adv F1 87.0 vs 87.7; CCR 0.0. Interim reading, to be confirmed at 5
  seeds: the POPE margin over the consistently-shuffled control comes from the symbolic
  claim path (lexical lens + T-Box logic + fusion), not from the compiled geometry, which
  the certificate alone needs — consistent with POES/AGCA (the geometry-using modules)
  being inert on POPE. Must be stated this way in Results/Discussion (R4).
- 13:35 GPUs 5–8 clear of foreign tenants; the five stage-2 retrains released to the queue (start as cards empty).

## Session 2026-09-24 (/goal continued: E08/E09 downstream, controls, final tables)
- 01:35 Found on resume: queue daemon and the E08/E09 chain had died with the previous session
  (2026-09-22 ~14:00). All 7 stage-2 retrains had finished; no downstream cells were submitted
  for fixed_curvature / cov50 / cov75 / cor10 / cor20; GPUs 5–8 idle. Random control 19/20
  (AMBER s4 OOM'd 09-23 10:49 under a foreign tenant). Restarted the daemon; submitted the
  30 downstream cells (POPE/GQA/certify P1, MuSLR/MMMU/captions P2; same frozen envs as the
  chain used); re-queued C7Rad4.
- 01:45 **Random-geometry control at 5 seeds**: POPE predictions identical to the full model
  (0/1000 differ on seed 0; Δ = 0.0000 over 5,000 paired questions), AMBER 88.7 vs 88.9 (4),
  CCR 0.0 vs 1.9. Combined with the shuffled control (−1.6 pp POPE, CCR 0.0): the QA gains
  come from the symbolic path (lens + T-Box logic + fusion); the compiled geometry is the
  certification substrate only. Written into RESULTS_DRAFT §5.5 as measured (R4);
  `reports/stats/e07/real_vs_random_*.json`. 10 downstream cells running on 4 cards.
- 03:15 Tables VIII/IX (seed 0, paired with the full model at seed 0; CCR column added):
  single_space / fixed_curvature = full on every downstream metric (POPE-adv 85.6/85.9 vs
  85.6; CCR 1.8/1.9 vs 1.9) → cones and learned curvature inert; box_only/cone_only/v1 fail
  the gate on all seeds. Coverage cov25/50/75: POPE-adv 82.9/81.4/85.1, OCR-in 33.8 at cov25,
  CCR 0.0/0.1/1.8 → coverage load-bearing. Corruption cor10/cor20: POPE-adv 86.0/85.8 (≈full)
  but CCR 4.5%/12.5% — the certificate certifies consistency with the given T-Box, so
  corruption inflates it; written as a soundness caveat (RESULTS_DRAFT §5.7). Caption cells
  for 4 variants + random AMBER s4 still running.
- 05:10 **All queued experiments landed** (queue empty; 42/42 E08/E09 cells, 20/20 random
  control). Final pass: 17 tables rendered; `verify_results.py` 0 errors; RESULTS.md 603
  cells; Figs 4–10 regenerated; Results §5.7 completed with the OCR columns (cov50/75 OCR-in
  32.2/39.6; cor10/20 44.4/46.2, OCR-held 98.6/97.8); register E08/E09 DONE.
  Remaining TBD cells in Tables VI–XII are the ablation rows' out-of-scope columns (each
  ablation toggles one component on the benchmark it acts on) and the random control's
  CHAIR/GQA/MMMU, which were never planned (the control targets existence QA and
  certification) — captions will say so.
- 05:25 Table X had been a v2-era DEV sweep on e07_no_lora_s0 (legacy). Queued the E10
  inference-time sweeps on the deployed gx23_s0–2 (DEV only: λ ×5 and top-k ×5 on gqa_dev
  n=500; β₀ ×4 on captions dev n=200; 42 cells, P2). Renderer: Table X = v2.3 block + legacy
  reference block; Table V prints n/a (not TBD) for ECE/Brier where the caption already says
  the method has no first-token letter distribution (post-hoc added to that list).
- 05:30 State at end of the experiment sweep: Tables III, IV, V, VI, VII, VIII, IX, XI, XII
  complete from JSON (17 tables rendered); Table X (DEV sweeps on the deployed checkpoints)
  landing (42 cells queued). verify 0 errors; RESULTS.md, Figs 4–10, REPRODUCE, register in
  sync. Open for the write-up: Table VII ablation rows deliberately cover only the benchmark
  each component acts on (caption); the random control has no CHAIR/GQA/MMMU cells by design.
  InternVL2.5 generality not run (separate environment) — stated as such in Table VI.
- 10:50 **Queue empty — every planned experiment landed.** Table X (E10 DEV sweeps on
  gx23_s0–2, 42 cells) rendered; verify 0 errors; RESULTS.md regenerated; register E10 DONE.
  No P0 experiment remains TODO/RUNNING. Next: manuscript assembly from
  `reports/manuscript_tables.txt` + `docs/RESULTS_DRAFT.md`; InternVL2.5 generality stays
  "not run" unless a separate environment is provisioned.
- 10:55 Table X final (β₀ rows needed the `_dev` method key the captions harness writes for
  --split dev): λ 76.1 at every value, top-k 76.0–76.3, β₀ OCR-in 40.7–41.3 / OVC 1.1 /
  CHAIR_s 32.8–33.7 (3 seeds each) — all three inference-time knobs flat within seed noise.
  Register E10 text corrected to the measured result (an earlier draft line claimed a β₀
  effect before the cells were read; removed).
- 11:20 Tables XIV/XV were still on legacy keys: Table XIV (MuSLR by depth) now reads the
  GROUND-X v2.3 MuSLR cells (E19, 5 seeds); Table XV rewritten as a v2.3 block (learned =
  deployed cells; oracle/random router modes on gx23_s0–2 queued: 18 cells, POPE/GQA/
  captions) with the v2-era rows as a reference block. Register: E00/E13/E17/E20 DONE
  (AIS numbers from GXDEV_ground_gx23_s0_fused_ais_zebra_s0), E16 BLOCKED on annotators
  (pack ready), E18 (qualitative panel) and E19-crossdomain (P2) remain TODO.
- 11:35 The 18 E15 router-mode cells on gx23 all aborted on the R6 guard: the E15 `_Shim`
  replacing `omp.router` exposed no `anchor` (the evidence lens reads `router.anchor`;
  AGCA reads `last_route_p`). Shim now forwards both from the real router; cells re-queued.
- 14:15 **Table XV on the deployed model** (3 seeds): learned / oracle / random router →
  POPE-adv 86.9 / 86.9 / 87.1, GQA 59.8 / 59.7 / 59.8, CHAIR_s 32.7 / 32.7 / 32.5 — router
  mode is inert at inference (claim path and S-CRD do not read it). Written into §5.5.
  Queue empty; register: every P0 experiment DONE; E16 blocked on annotators; E18/E19 manual
  or optional; InternVL2.5 not run. Memory files updated (project_ground, ground-working-rules).

## Session 2026-09-25 (Table XVII — cross-domain transfer, user request)
- Data: VQA-RAD (HF flaviagiammarino/vqa-rad; test 451) and SLAKE (HF BoKelvin/SLAKE; English
  test 1,061) in $GROUND_DATA/medvqa. VQA-RAD has 202/203 test images in train → every
  VQA-RAD train row on a test image is excluded from ontology mining and DEV. SLAKE splits are
  image-disjoint. UMLS needs a licence → the "UMLS subset" column is replaced by a medical
  T-Box compiled from SLAKE's released KG + train detection labels + VQA-RAD train phrases
  (`scripts/build_med_tbox.py`; 480 concepts, 494 ⊑, 5,559 ⊥, 409 role axioms; validates clean).
- DEV: `scripts/build_med_grounding.py` → grounding_med/dev_presence.jsonl (2,685 queries,
  569 images, 63 concepts) for the lens calibration and fusion fit only.
- Harness (additive, HARNESS_CHANGELOG 2026-09-25): `vqa_rad`, `slake` loaders; accgrp_closed
  /open; path-based DEV images; `GROUND_BASELINE_TBOX` gives the post-hoc verifier and
  KG-RAG the same medical T-Box.
- Protocol: identical GROUND-X recipe (stage-1 100k steps + gate, zero-shot lens with DEV
  layer sweep, stage 2 on the general mixture — no in-domain training, DEV fusion refit);
  results exp E23. Baselines greedy on full test sets → seed 0 only. Extra row: deployed
  GROUND-X with its general T-Box on the medical tests (isolates the domain ontology).
- 06:15 Medical lens DEV AUC came out 0.50 / 0.63 / 0.57 (L20/24/27) vs 0.95 on COCO.
  Cause: the first DEV split used SLAKE detection labels as positives and same-body-site labels
  as negatives, but SLAKE detections are not exhaustive — 16% of negatives were organs labelled
  on ≥25% of same-site images (e.g. liver on abdominal CT). Chain stopped before the fusion fit.
  DEV rebuilt from SLAKE train/val human-answered existence questions (795) + clean VQA-RAD
  rows (45): 840 true-labelled queries, 37 concepts. Old DEV and lens outputs set aside
  (`grounding_med/_superseded_detlabels/`, `checkpoints/_superseded_medlens_detlabels/`).
  Stage 2 unaffected (does not read the lens). Also: the claim path fires on 159/1,061 SLAKE
  test questions (15%); the rest are answered by the LM as the backbone answers them, which
  bounds GROUND's possible margin on Table XVII.
- 06:40 Lens on true-labelled DEV: L20 .563, L24 .794, L27 .765 → L24 (vs .952 on COCO; the
  lexical lens transfers to radiology only partly). Baselines landed (seed 0, full test):
  VQA-RAD backbone 56.3 (closed 76.9 / open 30.5), best = post-hoc 56.3 (identical outputs);
  SLAKE backbone 53.0, best = OPERA 54.4. GROUND-X with its GENERAL T-Box (5 seeds):
  VQA-RAD 55.3±0.5, SLAKE 52.4±0.2 — slightly BELOW the backbone (out-of-domain ontology +
  COCO-fitted fusion hurts). Medical-T-Box rows wait on stage 2 (5 seeds, ~5 h).
- 09:30 Medical fusion fit (DEV n=840, λ=1): LM-only acc .777 / F1 .822; fused acc .777 / F1 .804;
  evidence-only .763; weights (a, b, c) = (1.092, 0.378, −0.205) → the DEV-optimal rule leans
  on the LM; expect GROUND-med ≈ backbone. One eval (VQA-RAD s1) hit EOFError: the chain saw
  gxmed_s1/ground_modules.pt mid-write. Relocated/re-queued; chain now also requires the
  stage-2 queue job to be DONE before submitting evals.
- 09:45 Table XVII interim (GROUND-med seeds 0–3): VQA-RAD 55.6±0.1 vs backbone 56.3 (Δ −0.7,
  CI [−1.8,+0.4]); SLAKE 52.9±0.1 vs 53.0 (+0.1 ns) and OPERA 54.4 (−1.3 ns); general-T-Box
  GROUND 55.3 / 52.4. Negative transfer result written into RESULTS_DRAFT §5.8 with the three
  measured bottlenecks (claim path covers 15% of SLAKE test; lens DEV AUC .79; fusion no DEV
  gain). Seed 4 still training; stats in reports/stats/e23/.
- 10:55 **Table XVII complete** (5 seeds GROUND, seed-0 deterministic baselines): VQA-RAD
  55.6±0.1 vs backbone 56.3; SLAKE 52.9±0.1 vs OPERA 54.4; no significant difference; general
  T-Box 55.3 / 52.4. verify 0 errors; RESULTS.md 639 cells; register E19-crossdomain DONE.
  Open option (not started, needs the user's call): train the region head on SLAKE train masks
  — GROUND would then use in-domain supervision the zero-shot baselines lack.

## Session 2026-09-26 (/goal: Table XVII — GROUND below backbone/baselines)
- Round A (bug check, prediction diffs vs backbone, seed 0): GROUND-med differs from the
  backbone on only 13/451 VQA-RAD and 20/1,061 SLAKE questions. (i) Claim path flips correct
  "yes" to "no" (VQA-RAD 0/2 right, SLAKE 5/11) — weak medical evidence (lens DEV AUC .79);
  (ii) 11 NON-existence VQA-RAD answers also differ (net −1) → AGCA (λ=0.5) is still active in
  config A. SLAKE headroom: claim-path questions backbone 119/159; OPERA's lead is on Organ
  questions (167 vs 144 of 253).
- Round C: trained region head (the method's own RegionHead) on SLAKE TRAIN supervision —
  mask positives (masks precise: 0 false positives vs human answers, but incomplete: 197
  misses) + human yes/no + cross-location negatives; initialised AT the lens, early-stopped on
  held-out SLAKE-validation questions (`scripts/train_med_region_head.py`, job XDhead24).
  Disclosure required in the table: GROUND's evidence head uses SLAKE train annotations; the
  baselines are zero-shot.
- Round B: AGCA λ ∈ {0.5, 0} selected on new DEV benchmark `slake_dev` (SLAKE validation, 1,053
  questions, image-disjoint from test); backbone also run on it.
- 04:15 Trained medical head: held-out DEV AUC 0.704 (lens init) → 0.908 (best epoch 43),
  τ_e 0.21. Leak check: across ALL languages SLAKE shares 130 train/validation images, but the
  ENGLISH splits are image-disjoint (train∩val = train∩test = val∩test = 0), and the head uses
  English train images only → its DEV was clean. My first fusion split (grounding_med_val)
  filtered by all-language validation images and pulled in 99 English TRAIN rows → rebuilt from
  English-validation images only (162 rows); the fusion job built on it was pulled before running.
- 04:25 Trained-head fusion refit on held-out DEV (162 SLAKE-val + VQA-RAD rows, λ=1):
  LM-only acc .735 / F1 .767 → fused .790 / .789; evidence-only .772; fit (0.753, 0.260, −0.249).
  AGCA λ on slake_dev: 0.5 → 54.32, 0 → 54.23 (backbone 54.04) → keep 0.5. Queued 10 test
  cells (`ground_med_th`, 5 seeds × VQA-RAD/SLAKE) with this DEV-selected config.
- 04:40 Trained-head test cells (5 seeds): VQA-RAD 55.6±0.4 (Δ vs backbone −0.9, CI [−2.2,+0.2]),
  SLAKE 52.9±0.1 (Δ 0.0). Three Phase-4 rounds exhausted on the Table XVII deficit; written to
  DEFICIT_ANALYSIS.md and RESULTS_DRAFT §5.8; table shows the trained-head row with a
  supervision disclosure. verify 0 errors.
## BLOCKED
- Table XVII "GROUND best": not achievable legitimately with the current method — the claim path
  covers ≤15% of the medical test questions and OPERA's lead is on open Organ questions. Options
  only Tahir can choose: (a) report as is (recommended); (b) extend the method to answer
  attribute/organ questions from the ABox (new method component, new DEV protocol, re-run);
  (c) drop Table XVII from the paper (it is marked optional/P2 in the manuscript).
- 05:10 Round D (user asked to keep improving Table XVII): (1) head v2 — dense per-cell mask
  loss + split-half DEV (early-stop on SLAKE-val half A; fusion on half B + VQA-RAD), grid
  L20/24/27 × cell-loss on/off; (2) METHODOLOGY 4.2.4 abnormality claims (T-Box reasoning over
  ⊑ abnormality + located_in), the backbone's weakest SLAKE category (Abnormality 77/150);
  `scripts/diag/abn_fusion.py` fits their fusion on half B with leave-one-out accuracy.
- 05:20 Split-half fits on clean half B are too small to use: existence (102 rows) fused .725 vs
  LM .735 with evidence weight ≈ 0; abnormality only 14 rows (LOO .57 vs LM .79). Half-A AUCs of
  the head v2 grid (.972–.986 on ~60 rows) did not hold on half B. Switched to cross-fitting:
  5 folds over SLAKE TRAIN images, a head per fold, out-of-fold scoring of the fold's existence
  / abnormality questions, pooled fit with 10-fold CV accuracy (`scripts/xfit_chain.sh`,
  `scripts/diag/merge_oof_fusion.py`). Test untouched.
- 05:30 Cross-fitted out-of-fold DEV (1,018 SLAKE-train rows, each scored by a head that never saw
  its image): existence LM .792 → fused .878 (10-fold CV), evidence-only .858; abnormality LM
  .818 → fused .853, evidence-only .859. Fits: existence (0.820, 3.625, −2.336), abnormality
  (0.613, 3.597, −0.833). Deployed config (`gxmed_xfit_config_A.env`): full-train head v2 L24
  + both fusion rules; 10 test cells queued (`ground_med_x`, 5 seeds).
- 05:45 First cross-fitted test run: SLAKE 52.2–52.4, VQA-RAD 54.1–54.8 (both below backbone).
  Diagnosis (no selection): abnormality claims WORK on SLAKE test (58 vs 51 right of 70), but
  existence claims answered "yes" 36/150 times vs gold 70 → −13. Cause = my bug: the existence
  fusion was fitted on raw evidence (λ=0) but deployed with GROUND_CLAIM λ=1 (conflict-penalised
  evidence). Merge script now fits on the inference-time feature and picks λ by out-of-fold CV
  (λ=0: .878; 0.5: .804; 1.0: .802) → deployed λ=0. Mismatched cells relocated
  (E23/_superseded_lambda_mismatch/); SLAKE re-running. VQA-RAD: claim path hurts there (different
  image source); whether to enable it is decided on the 45 clean VQA-RAD DEV rows (job XDradgate).
- 05:50 VQA-RAD gate (DEV, 45 clean rows on non-test images, full head, deployed existence fit):
  LM 33/45 right, fused 28/45 → claim path OFF for VQA-RAD (SLAKE-trained evidence does not
  transfer to VQA-RAD's image source). No VQA-RAD DEV rows exist for abnormality claims, so they
  are off too. VQA-RAD cells re-queued with claims off (`gxmed_xfit_config_A_vqarad.env`).
- 06:05 **Table XVII after round D (GROUND-X 4.2.4, cross-fitted, 5 seeds):** SLAKE 54.5±0.1 vs
  backbone 53.0 (Δ +1.5, CI [+0.5,+2.6], Holm p .008) and OPERA 54.4 (+0.1 ns) → highest in the
  table, statistically tied with OPERA. VQA-RAD (claims off by DEV gate) 55.7±0.3 vs backbone 56.3
  (−0.4 ns), OPERA 55.2 (+0.7 ns). Remaining VQA-RAD difference = AGCA on open answers; AGCA λ
  now decided on vqa_rad_dev (734 train rows on non-test images). verify 0 errors.
- 06:35 **Table XVII final.** SLAKE 54.5±0.1 (best; +1.5 vs backbone, Holm p .008; +0.1 vs
  OPERA n.s.; closed 77.3 vs 74.0/73.6). VQA-RAD 56.1±0.0 (AGCA off by vqa_rad_dev: 55.04 vs 54.90
  vs backbone 54.77) — tie with backbone 56.3. Main GROUND column = 4.2.4 DEV-selected config;
  zero-shot-lens row kept (no in-domain supervision). Draft §5.8, register, DEFICIT_ANALYSIS
  updated; verify 0 errors.

## Session 2026-09-27 (/goal: qualitative analysis + remaining top-tier experiments)
- Plan (mandatory for a top-tier submission, beyond the finished tables): (1) E18 qualitative panel
  with ontology attribution incl. failure cases — examples chosen by a fixed seeded rule, not by
  hand; (2) E24 quantitative error analysis of the claim path (Table XIX); (3) E16 human
  evaluation stays BLOCKED — it needs real annotators and cannot be simulated. InternVL2.5 and
  larger backbones: not run (separate env / 48 GB cards) — listed in Limitations.
- `scripts/analysis_instrumented.py` re-runs GROUND on every claim-path test question with the
  frozen config and records m, e, P(yes), ABox entities and the axioms used; `scripts/
  make_qualitative.py` renders Fig. 10 + reports/qualitative_cases.md; Table XIX in the renderer.
- 03:50 E18 done: 16 qualitative panels (POPE, SLAKE, captions) + reports/qualitative_cases.md,
  Results §5.10. Findings: SLAKE wins come from abnormality claims through ⊑/located_in; POPE
  failures are evidence false alarms; zero-shot ABox holds junk entities ("a", "yellow");
  medical T-Box lacks located_in for generic findings (nodule, mass, effusion, infiltrate) — a
  concrete ontology fix, not applied (would need a re-run); all 4 caption cases are CHAIR lexical
  artifacts ("orange accents"). E24 done (Table XIX). E16 human eval remains BLOCKED (annotators).

## Session 2026-09-30 — reviewer-requested experiments (Phase 6, E26–E44)

Input: `Reviwer suggestion.txt` + `GROUND_Tahir (4).pdf` (draft with legacy/hand-carried numbers).
Registered E26–E44 (docs/EXPERIMENT_REGISTER.md, Phase 6). Status at end of session:

- **Landed (CPU, from saved predictions/checkpoints):** E30 fusion label efficiency; E31 cross-table
  cell audit (582 cells, 0 conflicts; verify_results enforces) + docs/PAPER_RECONCILIATION.md;
  E34 ontology audit (held-out axioms entailed by T_train: 34/909 ⊑, 1/829 ⊥, 103/2526 roles —
  excluded from E36; 0 unsat; audit pack of 300 axioms for annotators) + E41 clean-reference
  fidelity (cov25 geometry: 0.999 vs own T-Box, 0.316 vs clean); E39 statistics v2 (image-clustered
  bootstrap; POPE Δacc vs backbone +1.54 [0.78, 2.36]; adv-F1 not significant after Holm over 34
  tests; all reasoning benchmarks non-inferior at 1 pp); E42 caption trade-off (S-CRD costs object
  recall 68.5→64.0: a loss, reported); E43 params/cost (20.7 M trained); E44 strict OCR extractor
  (Table V re-pointed; OCR-held = 100.0 for every method).
- **Harness/extractor finding (HARNESS_CHANGELOG 2026-09-30):** the OCR same-entity rule paired
  determiners/attribute nouns ("a"+"white", "white"+"plate") — junk violations for every method;
  strict mode (physical, non-stoplist pairs) added additively; discovered before any score.
  Also recorded: Table V's OCR had been scored against the v21 `data/ontology` split for every
  method while the deployed model uses ontology_v23c.
- **Claim-parser v4.2.5 (E26, NOT yet adopted):** bare-claim rule; DEV diff job P425dev queued
  (waits for a GPU slot). Adoption → METHODOLOGY bump + re-run of AMBER-d/GQA/SLAKE/VQA-RAD GROUND
  cells; the withdrawn E25/E29 AMBER/GQA cells are in queue/withdrawn_parserfix.
- **Code ready, GPU pending:** E32 entity-level certification metrics (certify.py, CRD mention id;
  unit test of the Dog(e)∧Vehicle(e) case); E37 grounding audit script + oracle-ABox switch
  (`GROUND_ORACLE_ABOX`, image keys in harness/captions); E33 entity-coherent claim score (DEV job
  E33dev queued); E38 ASD/AOD baseline ported from the official repo (Qwen2.5-VL supported; direction
  trained on DEV, not on test — job AODdir queued). SHARP/VLI: no public code.
- **Running:** E25 fill-ins (re-queued after SIGTERM kills on 09-28), E36 (strict, entailed-excluded),
  E40 image-overlap audit.
- **Blocked / waiting:** E35 matched-training controls need free cards (GPUs 5–8 carry the user's
  `tahir_Ont-code` jobs, 18–24 GB each; our evals co-place, trainings cannot); E16 annotators.
- New tables in reports/manuscript_tables.txt: V (E44), V-legacy, IX-b (E34/E41), XI-b (E43),
  XX (E36), XXI (E42), XXII (E39).
- 02:xx–06:xx (cont.) **Parser v4.2.5 adopted** after the DEV diff (gqa_dev .748→.752, 20 changed,
  18 flips; reports/stats/e26/). 101 + 18 superseded GROUND cells (AMBER-d/GQA/SLAKE/VQA-RAD; main,
  controls, ablations, Table XVII sub-rows, LLaVA GQA, E08/E09 v23 GQA, E15 router GQA) relocated to
  `_superseded_parser_v424/`; ~110 re-runs queued (R26*), E29 chain relaunched (NL*), E32 certify
  (C32*), E37 audit + oracle cells (G37/O37*), E27 cells (X27*), E35 trainings (E35*), E38 chain
  (AODdir → aod/vti cells). Queue: 167 pending, 8 running; the user's jobs on GPUs 5–8 limit slots.

## Session 2026-10-01/02 — reviewer round: GPU results landed

- **E26 done** (106 re-runs, 119 superseded cells relocated): parser v4.2.5 leaves GQA/SLAKE/VQA-RAD
  unchanged; AMBER-d F1 87.4 = backbone (was 88.9) — every GROUND configuration sits in 87.2–87.7
  on AMBER. Results §5.1/§5.5/§6 rewritten from the tables; Table XIII bootstrap regenerated
  (values unchanged); E39/E40b recomputed.
- **E29 done:** lens + fusion without T-Box reasoning = full model on POPE (89.2 vs 89.1) and AMBER;
  T-Box contributes ~0.9 CHAIR_s only. **E35 done:** LoRA-only ↑GQA/MMMU, ↓adv-POPE/AMBER;
  write-back correction = deployed. **E37 done** (audit v3 after two metric fixes: router scored at
  the emitting position q−1 → top-1 50.8 / top-8 81.2; lens AUC .959, ECE .133; oracle ABox does
  not raise POPE). **E32 done:** certification sound but 2.1% of assertions / 0.7% of mentions.
  **E33 done:** entity-coherent claim score not better on DEV → not adopted. **E38 done:** AOD
  (official code, DEV direction) below backbone on POPE, best MMHal; VTI port ≈ backbone on POPE,
  best AMBER, worse CHAIR/reasoning. **E27 done:** MME-hal/HallusionBench null results.
- Queue operations: GPU 8 hosted a 38 GB POES-on AMBER job that OOM-killed co-located cells → job
  stopped and re-queued exclusive; AMBER, AOD heavy and MMMU/MuSLR AOD cells marked exclusive via a
  shell-safe `profile_cost` marker (first marker had parentheses → `/bin/sh` syntax error, fixed);
  legacy E07 ablation cells that the relocation glob swept up were moved back (verify 0 errors);
  harness now logs the first generation exceptions (two LLaVA GQA aborts were OOMs).
- Tables added: XXVI (E27); XXII–XXV updated; 757 rendered cells, 0 cross-table conflicts.
- 2026-10-02 close: queue drained (0 pending/running); every E26–E44 cell landed; 26 tables, 763
  rendered cells, 0 cross-table conflicts, 0 TBD, verify 0 errors, 96 tests green. Open: E16 (human
  eval) and E34(d) (ontology audit pack) — annotators; LaTeX tables to be regenerated from
  reports/manuscript_tables.txt by Tahir.

## Session 2026-10-02 (advisor round, Phase 7 — figures and captures)

- Figure pipeline built (`scripts/figures/*.py`, `make_all.sh`, shared `style.py`); 17 publication figures in
  `reports/figures/paper` regenerated from JSON: runtime/memory, AGCA scaling, coverage/corruption, geometry
  variants, forest plot, DEV sweeps (η panel pending), reliability diagrams, boxes, Poincaré cones + cone test,
  latent PCA/t-SNE/UMAP, POES movement, POPE and caption qualitative panels, component grid, router confusion,
  attention maps + summary, S-CRD probability shift. `reports/complexity_table.md` (params, training hours, latency,
  memory, FLOPs). Every number in the new RESULTS sections (§5.25–§5.31) traces to a metrics JSON (E45–E49, E52
  analysis dirs written by the scripts).
- Captures landed: E45 latent (876 mentions), E47 POES movement (865), E48 attention (24 images), E49 S-CRD trace
  (60 captions), E37 audit v4 → E52. Failures fixed and resubmitted: E48 device mismatch, E49 set→JSON, E43 FLOPs
  sdpa assertion (eager attention).
- Honest findings written up: cones saturate (ψ=90° for 94.5% of parents; Limitation 13); boxes use ~9/128 coords;
  GROUND projection does not raise category separability; AGCA bias barely moves attention (L1 0.059); S-CRD
  contested-token precision 31% (69% of penalised COCO tokens are present objects) — explains recall loss and the
  balanced caption fix/break count (58/59); router person-attractor (36% of animal/vehicle mentions → person).
- Running/queued: E50 component-grid "both off" cells (CGnfag* landed, CGnsag* captions running), η DEV sweep (24
  ET* cells, released after the dims trainings started), E51 dims chain (S1d64/S1d256 training on GPU 5, then
  S2d*, then D*), E43 FLOPs attribution (nocrd, nocrd_noomp). Queue gotcha: heavy jobs starve while light jobs pend;
  park light jobs in `hold_eta` to let trainings start.
- Next: when the η cells land → fig_sweeps η panel + E50 table; when E51 lands → dims table/figure + RESULTS
  §5.32; when attribution FLOPs land → complexity table rows; final render/verify; LaTeX regeneration by the user.

## BLOCKED (2026-10-02 10:05)

- A foreign tenant (`ycyoon`, plangen venv, 17.8 GB steady) now holds every card 5–9. The daemon's training rule
  (empty card, <14 GB) cannot place `S2d64` / `S2d256` (Stage-2 peaks 28–37 GB, which would exceed 48 GB next to
  the tenant), so the E51 chain will wait at Stage 2 until the tenant leaves; `scripts/e51_dims_chain.sh` keeps
  polling. Light evals still place one per card (17.8 + ~18 GB). Not touching foreign processes (user rule).
- 11:25 queue daemon patched and restarted (old pid 6783 → new): (i) at most one launch per card per scheduling
  pass — the foreign tenant's processes restart periodically and a card can read ~0 GB for one poll, which placed
  two evals on gpu 5 four times in a row and OOMed them (ETg1s0/ETp1s0/ETg2s0/ETp2s0/ETp0.25s1, all retried);
  (ii) running jobs are re-adopted by pid on restart (`_Adopted`), so bookkeeping survives a restart. The five
  running jobs (CGnsag0–2, ETg0.25s1, ETp0.5s0) were adopted.
- 15:00 close of the advisor round: η DEV sweep complete (24 cells; η=0 kept, ADR-007); component grid complete
  (6 cells); FLOPs attribution (OMP = all per-token overhead); E52 confusion; all figures/tables/RESULTS §5.25–5.33
  committed; verify 0 errors, 96 tests. Daemon restarted three times today (one-launch-per-card, re-adoption,
  loading reservation, KeyboardInterrupt heuristic) — one daemon (pid 31576) running; queue empty except S2d64 /
  S2d256 waiting for an empty card. Open: E51 Stage 2 + D64/D256 evals (chain armed; blocked by the foreign tenant),
  E16 human eval, E34(d) annotators, LaTeX regeneration from reports/manuscript_tables.txt by the user.

## Session 2026-10-03 — G06 (conflict score exceeds [0,1])

- Root cause: `entity_conflicts` summed thresholded lifted disjoint evidence (unbounded, up to 23) instead of the
  Eq. (7) maximum; S_t term missing. Fixed (METHODOLOGY 4.2.6, ADR-008): bounded max with per-entity assertion
  history, provenance fields, legacy sum only behind GROUND_CONFLICT_REDUCE=sum. 12 tests; 108 green.
- Figures 3/7 regenerated from corrected records (E24_gx23c, E49_gx23c); legacy records relocated; record audit.
- DEV: presence 3/600 flips, fusion re-fit unchanged, captions 100% differ; γ_O re-selected on DEV → 8.
- E54: 45 corrected-runtime cells (γ_O=1 and γ_O=8, 5 seeds) + strict OCR rescoring; Table XXX. Deployed v4.2.6 =
  γ_O=8: POPE-adv 88.0, CHAIR_s 32.8, CHAIR_i 17.8, strict OCR-in 70.2, OVC 0.45, AMBER-d 87.6, AMBER-g CHAIR 9.2,
  MMHal 3.9, CCR 1.9. Report: docs/G06_resolution_report.md; LaTeX edits: docs/G06_manuscript_patch.md.
- Open: optional re-run of E21 caption ablations / Figure 8 under γ_O=8; E51 Stage 2 still blocked by the tenant.

## Session 2026-10-04 — G07 (cross-entity support/conflict in the claim path)

- Finding: deployed claim rule combined pooled evidence with the minimum conflict over all entities (every firing
  cross-entity: 20/961 POPE, 31/600 presence-dev); Figure 7 printed non-witness conflicts. Paper Eq. (14) (same
  entity) adopted as deployed rule after a pre-registered DEV comparison (ADR-009; 94.0 vs 94.5 fused acc, within
  the 0.5 pp margin); METHODOLOGY 4.2.7; `claim_score_detail` records witness/evidence source/same-entity flag/
  cross-entity conflicts; tests/test_claim_entity.py; 114 tests green.
- Figure 7 regenerated from `E24_gx23s_pope_analysis_s0` (0 cross-entity uses in 961 rows, audit JSON).
- E55 (`ground_gx23s`, 16 cells): POPE 91.1/89.5/88.3 F1, acc 90.0; AMBER-d 87.1; MME 92.5; HB 66.3. Table XXX row 4.
- Queue: daemon restarted once with GROUND_GPUS order 8,9,5,6,7 so an exclusive job lands on an empty card first;
  two AMBER-d seeds restarted after OOM/slow co-location with the user's Ont-code jobs (not touched).

## Session 2026-10-05 — G08 (claim-fusion ablation) and G09 (CHAIR audit)

- G08: ablation is inference-only (GROUND_FUSION removed, nothing else); captions byte-identical with/without the
  branch (0/500 differ × 3 seeds); branch activations 0/50 on caption prompts, 50/50 on presence questions, 1/50 on
  GQA; LM-only path identical across legacy and v4.2.7 environments. E56 re-run under v4.2.7 running (Table XXXI).
- G09: Table 1/7 CHAIR_s 24.4 has no run behind it (store-wide search); §V-N1 counts are E19 seed 0 (31.6/31.8).
  chair_audit/ recomputes all 20 runs with the frozen scorer (exact match), verifies pairing and marginals; deployed
  gx23c8: 32.8 ± 1.7 (CHAIR_i 17.8 ± 0.9); Figure 8 regenerated from gx23c8 seed 0 (70/62/88/280).
- 05:10 G08 closed: E56 18/18 (Table XXXI); v4.2.7 pair matched seeds: POPE acc −2.37, adv F1 −1.99, AMBER-d +0.53,
  CHAIR/GQA/MMMU 0.00; verify 0 errors.

## Session 2026-10-07 — Ontology inspection views (no experiments)
- Published an interactive browser view of T-Box v23c (hierarchy tree, concept card, axiom browser,
  curvature subtrees) at https://claude.ai/artifact/J3RcpX2u8cC7ybkmNhJnmP; data = tbox_full.json +
  train/held splits, no edits to any T-Box file.
- Exported the same T-Box to Neo4j import CSVs at `$GROUND_CEPH/neo4j_export/` (concepts, subsumption,
  disjointness, roles; `split` property marks train/held) with `import_load_csv.cypher`,
  `example_queries.cypher`, README. Installed Neo4j Community 5.26 + JDK 21 under
  `$GROUND_CEPH/tools/` (nothing on /home), bulk-imported 30,000 nodes / 47,917 relationships
  (counts match the JSON exactly), server bound to 127.0.0.1:7474/7687 in tmux `neo4j_ground`.
  Access and restart instructions: `$GROUND_CEPH/tools/neo4j_ground/README_RUN.md`.
- GPUs untouched; nothing of mine running.

## Session 2026-10-11 (vNext workspace experiments/ground_vnext_20261010T021748Z)
- Ran: lexical-ambiguity OntoControl (VNLEX*), evidence-noise robustness, final statistics (48 OntoControl comparisons, all Holm-significant), full figure set
  (figures_final/, 18 figures) and FINAL_PAPER_TABLES/FIGURES.tex via scripts/generate_all_paper_artifacts.py; named deliverables via scripts/build_deliverables.py.
- METHODOLOGY.md doc revision: §11 GROUND-ONTO and §E 21 code-verified errata for deployed 4.2.7 (no behaviour change). pytest: 153 passed.
- verify_results.py: 22 errors, all in runs that feed no table (Cursor-session MMHALLOCK, partial E57 cg13 MMHal answers, one CHAIRDEV3 dir).
- Pending: VNEF2 re-profiling (needs an idle GPU; releaser log $GROUND_CEPH/logs/vnef2_releaser.log).
## BLOCKED
- Manuscript integration of the new tables/figures and the reframing around GROUND-ONTO is the author's call (title/claims change).
