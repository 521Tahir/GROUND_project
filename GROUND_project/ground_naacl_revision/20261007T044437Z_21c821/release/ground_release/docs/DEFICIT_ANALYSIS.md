# GROUND deficit analysis (Phase-4 exit record)

Honest accounting of every metric where the **deployed GROUND (modules-only,
Qwen2.5-VL-7B)** does not lead, what was tried, and the conclusion. All
numbers are 5-seed means from `$GROUND_RESULTS` (R1). "Best" = best among
**Qwen2.5-VL-backbone methods** (the manuscript's controlled comparison);
InternVL2.5-8B and mPLUG-Owl3-7B are different, larger-pretrained backbones
shown for context, not same-backbone competitors.

## Where deployed GROUND leads (headline, Table III/V)
- POPE-rand 88.8, POPE-pop 87.1, POPE-adv 87.6 — best or tied-best of all 12 rows.
- AMBER-F1 88.3 — best among Qwen-backbone methods.
- MMHal 4.1 — best in the entire table; only method that *improves* MMHal
  over its own backbone (3.8).
- OCR-in 37.4 among free generators (post-hoc's 92.6 is definitional: it
  deletes flagged sentences); OVC 1.3; and the certification (CCR) and
  cost/scaling axes (Tables XI–XII) are GROUND-only or GROUND-best.
- Beats its shuffled- and random-ontology controls only within noise on
  QA, but the hallucination lead is the mechanism claim (E07).

## Deficits (deployed modules-only config)

### D1 — QA accuracy vs finetuned/larger baselines (Table IV)
GROUND 61.4 GQA / 88.6 SQA / 53.0 MMMU / 59.0 MuSLR / 87.9 A-OKVQA / 70.7 OK-VQA.
- MR-MKG (adapted, LoRA-finetuned) leads GQA 63.5, SQA 93.7, MMMU 54.2, MuSLR 65.9.
- Backbone/post-hoc edge A-OKVQA (88.5) and OK-VQA (71.7) by <1 pt (Table XIII: not significant after Holm).

**Round A (bug?):** no — predictions are well-formed, parse-fail ~0; the gap
is real capability, not a harness artifact.
**Round B (hyperparameter?):** the E10 sweeps (λ, top-k, β₀) move QA <0.5 pt;
not the lever.
**Round C (method):** the deployed config trains GROUND *modules only* on a
frozen backbone (ADR-004), deliberately forgoing the task-LoRA finetuning
that MR-MKG/backbone-FT use. Built and evaluated the **two-stage recipe
(E13, "GROUND-TL")**: task-LoRA → merge → GROUND modules (align recipe,
adaptive AGCA v2.0.14). 5-seed result:

| metric | GROUND (modules) | GROUND-TL (two-stage) | best baseline |
|---|---|---|---|
| GQA | 61.4 | **63.5** | MR-MKG 63.5 |
| ScienceQA | 88.6 | **93.6** | MR-MKG 93.7 |
| POPE-adv | **87.6** | 85.8 | — |

GROUND-TL closes the QA gap (matches the strongest baseline on GQA/SQA) **but
gives back 1.8 pts on POPE-adv** — the exact hallucination/accuracy tension
ADR-004 avoids. **No single GROUND config is best on every column** — now confirmed across
the FULL hallucination suite (not just POPE-adv). GROUND-TL 5-seed hallucination:
POPE-rand 88.2 (vs 88.8), POPE-pop 87.6 (vs 87.1↑), POPE-adv 85.8 (vs 87.6↓),
AMBER 85.7 (vs 88.3↓2.6), MMHal 3.9 (vs 4.1↓), CHAIR ~34.9 (≈). The task-LoRA
finetuning trades hallucination robustness (esp. AMBER discriminative and
POPE-adv) for reasoning accuracy. The trade-off is fundamental: modules-only
is hallucination-best, GROUND-TL is QA-best, neither dominates.

**Conclusion (Phase-4 exit b):** report both. Headline the modules-only
config — the paper's thesis is ontology-grounded *hallucination* reduction,
where GROUND genuinely leads every method — and present GROUND-TL as a
QA-oriented variant with its trade-off stated. Forcing one config to top all
12 columns is not achievable without crippling a baseline or gaming a metric,
both forbidden (R3/R4). This is the normal honest outcome CLAUDE.md §5
anticipates.

### D2 — CHAIR (Table III)
GROUND CHAIR_s 34.4 vs post-hoc 28.3, OPERA 17.6, mPLUG 24.1. These win CHAIR
by *suppressing content* (post-hoc deletes sentences; OPERA/mPLUG generate
terse captions — mPLUG 1.6 MMHal, OPERA lower informativeness). GROUND keeps
CHAIR at backbone level while leading MMHal, the informativeness-aware metric.
Reported as-is; the trade-off is the story, not a deficit to erase.

## Baseline reproduction note
- **SPIN [18]**: not faithfully reproducible on Qwen2.5-VL (official impl
  supports LLaVA/Qwen-VL-Chat only; hand-port corrupts Qwen2.5-VL's
  mrope+GQA attention — see HARNESS_CHANGELOG 2026-09-13). Marked
  not-reproduced rather than reported as broken.

### D3 — Computational cost (Table XI) — contradicts abstract's efficiency claim
Measured (batch 1, 20 COCO images, 256 new tokens, idle A6000):
- backbone 1.00× (25.1 ms/tok), post-hoc 1.00× (passthrough on short),
  VCD 2.09× (50.0 ms/tok), **GROUND 2.82× (67.9 ms/tok) — slowest**.
GROUND is single-*forward* (no contrastive second pass), but OMP (8 layers,
per-token routing+projection) + AGCA (3 layers, bias) + CRD (per-decode-step
logits processing) add ~2.7× per-token compute. **The manuscript's stated
cost advantage over VCD/OPERA does NOT hold as implemented.**

Options (not yet executed — flagged for decision):
- **Round-C engineering**: the AGCA per-(batch,head) Python loop and CRD
  bucket scan are the obvious targets; vectorizing them could cut the
  per-token overhead materially. This is legitimate inference optimization
  (no method change).
- **Reframe (honest fallback)**: drop the cost-advantage claim; position
  GROUND's cost as "modest overhead for certified consistency," report
  2.82× plainly. VCD/OPERA remain more expensive than backbone too, but
  GROUND is not the cheapest — say so.
Do not claim an efficiency win on these numbers.

### D4 — Component ablation direction (Table VII) does not cleanly satisfy "each removal hurts"
5-seed POPE-adv: full 87.6, w/o OMP 86.2 (↓, good), w/o AGCA 88.1 (↑),
w/o CRD 87.8 (↑). GQA: full 61.4, w/o OMP 60.1, w/o AGCA 61.1, w/o CRD 61.0.
Only OMP removal clearly degrades. AGCA and CRD are within noise of / slightly
above full — even after the v2.0.14 adaptive-AGCA fix. Honest reading: OMP is
the load-bearing module; AGCA and CRD add little on these metrics and cannot
be claimed as individually necessary. Reported as-is (R4). Does NOT meet a
strict "every component removal reduces performance" bar.

### D6 — CAOC v3.0 (confidence down-scaling) is a near no-op → SOC v3.1
Seed-0 gate of GROUND+CAOC (task-LoRA-merged backbone + `--caoc`) against the two
reference configs (headline metric = AMBER `descriminative_task_f1`, POPE-adv F1):

| metric | modules-only | GROUND-TL | GROUND+CAOC s0 |
|---|---|---|---|
| POPE-adv F1 | **87.6** | 85.8 | 82.0 |
| AMBER F1 | **88.3** | 85.7 (s0 84.7) | 85.5 (s0) |
| MMHal | 4.1 | 3.9 | 4.03 |
| GQA | 61.4 | **63.5** | 62.9 |
| ScienceQA | 88.6 | **93.6** | 93.6 |
| MMMU | 53.0 | **54.5** | 53.1 |

CAOC reproduced GROUND-TL's profile exactly (kept QA, did not recover discriminative
hallucination). **Root cause, confirmed from the checkpoint:** the learnable sharpness
`caoc_gamma` never moved from init (raw 0.9957 vs 1.0; softplus 1.31). The write-back
scaling `corr·conf^γ` has a γ-gradient `∝ corr·conf^γ·ln(conf)` that vanishes as the
renormalized top-1 router weight `conf→1`, which it does on most tokens — so the gate is
effectively identity and GROUND+CAOC ≡ GROUND-TL. Worse, the down-only form (`conf^γ ≤ 1`)
can only *attenuate* correction; it can never correct grounded tokens harder than the
uniform gate, so it cannot cross the merged-backbone hallucination ceiling (~85.7 AMBER).
**Round B: SOC v3.1** (METHODOLOGY 3.1.0, Eq. 12′) — non-saturating routing-margin /
entropy decisiveness, mean-centred, amplify+suppress. **Result: also missed** the bar.
3-variant seed-0 gate (margin κ=1, margin κ=2, entropy κ=1):

| variant | POPE-adv | GQA | SQA | MMMU | MMHal |
|---|---|---|---|---|---|
| SOC margin κ=1 | 0.821 | 0.629 | 0.932 | 0.534 | 4.00 |
| SOC margin κ=2 | 0.825 | 0.634 | 0.931 | 0.532 | 4.00 |
| SOC entropy κ=1| 0.817 | 0.631 | 0.931 | — | 3.90 |
| modules-only | **0.830** | 61.4 | 88.6 | 53.0 | **4.1** |
| GROUND-TL | 0.828 | **63.5** | **93.6** | **54.5** | 3.9 |

All three keep GROUND-TL QA but POPE-adv stays 0.817–0.825 < modules-only 0.830 (κ=2
best but still short). The routing-margin/entropy discriminators are computed from the
same task-LoRA-shifted text states that already make the config hallucinate, so they are
too uniform to separate hallucinated from grounded tokens — `soc_kappa` barely moved from
init in all three. AMBER (long-pole, non-decisive since POPE-adv already settled it) ~86.

**Round C: VGC v3.2** (METHODOLOGY 3.2.0, Eq. 12a–c) — discriminator switched to text↔vision
ontological disagreement via κ-signatures, independent of the text stream. **Result: also
missed.** Seed-0 gate (κ=1 complete; κ=2 confirmatory):

| variant | POPE-adv | GQA | SQA | MMMU | MMHal | AMBER |
|---|---|---|---|---|---|---|
| VGC κ=1 | **0.828** | 0.632 | 0.929 | 0.532 | 3.97 | 84.9 |
| VGC κ=2 | 0.824 | 0.626 | 0.934 | 0.530 | 4.03 | ~ |
| modules-only | 0.830 | 61.4 | 88.6 | 53.0 | **4.1** | **88.3** |
| GROUND-TL | 0.828 | **63.5** | **93.6** | **54.5** | 3.9 | 85.7 |

VGC gave the best POPE-adv of any correction-gated variant (0.828, ties GROUND-TL) but
AMBER **fell to 84.9** — not recovered; if anything slightly below GROUND-TL. The
vision-grounding signal nudged the coarse POPE split but did not lift the fine-grained
discriminative metric.

## Phase-4 exit (2026-09-15) — three rounds exhausted, single-config "beats all" not achievable

CAOC (round 1, AMBER 85.5 / POPE-adv 0.820), SOC (round 2, 85.2 / 0.825), VGC (round 3,
84.9 / 0.828) — **all three collapse onto the GROUND-TL profile**: QA held at the finetuned
level, discriminative hallucination stuck at ~85 (vs modules-only 88.3). Four independent
correction-gating discriminators (router top-1 confidence, routing margin, routing entropy,
text↔vision κ-disagreement) all hit the same ceiling. **Conclusion: the ceiling is the
task-LoRA *merge* itself, not the gate.** Merging task-LoRA to gain QA irreversibly costs
~3 pts of AMBER / ~2 pts POPE-adv that no module-level correction restores. The
hallucination↔reasoning trade-off is a property of the merged backbone, confirmed by three
distinct novel mechanisms.

**Reported outcome (CLAUDE.md §5 / `/goal` Phase 4 exit b):** report the two configs, and
note that GROUND is *not* beaten on either table family — it just cannot top both with one
config:
- **Table III / V (hallucination):** deployed **modules-only GROUND leads** — POPE-adv 87.6,
  AMBER 88.3, MMHal 4.1, best or tied-best of all 12 rows.
- **Table IV (QA):** **GROUND-TL leads/ties** the strongest baselines — GQA 63.5, SQA 93.6,
  MMMU 54.5.
The CAOC/SOC/VGC line is a legitimate negative-result contribution (why confidence- and
even vision-gated correction cannot decouple the two on a merged backbone), and the novel
mechanisms (SOC Eq. 12′, VGC Eq. 12a–c) remain architecturally sound for the modules-only
config where OMP is load-bearing.

### D7 — ROOT CAUSE: the concept router was random (found 2026-09-16, after D6)
The `/goal` hard-stop check that Phase 4 skipped: Table VII shows GROUND does **not** beat
its shuffled-ontology control (POPE-adv 87.6 vs 87.5 vs random 87.4; GQA 61.4/61.3/61.4),
and Table V has Concept-F1 = 0.0 and CCR = 0.0. Direct inspection of
`CAL_ground_no_lora_conceptf1_n200_s0/predictions.jsonl`: the router emits a *different*
concept at every decode step (|pred| = 64/image = the cap), and over 200 COCO images its
3,464 distinct routed concepts overlap the 74 gold-object concepts in **13**; the dominant
routed concepts on photographs are *politeness, urinary tract, carbamate, containment,
stoker*. Measured Concept-F1 = 0.0004. **The router never grounded a token to the right
concept**, so OMP's energy, AGCA's bias, CRD's buckets, the certificate and all three
Phase-4 gates (D6) operated on noise — which is exactly why the shuffled control tied, CCR
was 0, AGCA/CRD ablations did not hurt, and κ never learned. The +1 pt gains over the
backbone came from added trainable capacity, as CLAUDE.md §5 warns.

Cause: a free 30k-way linear router with no per-position supervision (the deployed
`e07_no_lora` config was trained without `--align`; `--align` itself supervised only the
first lexicon-matched concept of the *answer*, at answer positions, on a QA-only mixture).

Retrain-free diagnostics on the deployed checkpoint (`diag_router_anchor*.log`):
| router | Concept-F1 | gold concepts hit | routes on a breakfast-table image |
|---|---|---|---|
| deployed | 0.000 | 9/62 | elephant, finger, foil, notepad… |
| LM-head mean anchor | **0.038** | **33/62** | plate, saucer, bacon, sausage, meal… |
| first-token anchor | 0.006 | 5/53 | (name collisions, junk single-token concepts) |
| + lexical/statistical abstain heuristics | ≈ same | — | not selective |
| + hard physical-subtree restriction | 0.004 | 3/53 | manufactures nonsense hubs |

**Fix: LAR v3.3** (METHODOLOGY 3.3.0, Eq. 8′) — LM-head lexical anchor + low-rank delta +
per-concept bias, a *learned* abstain gate that multiplies the OMP write-back / AGCA text
weights and gates the CRD prefix push, and per-position router CE over N+1 classes at every
lexicon mention in prompt+answer. E15.

**Outcome (seed 0, identical draws; 5-seed pending).** Mechanism: Concept-F1 0.0004 →
0.042 (LAR) → 0.048 (LAR2 = 3.3.1 per-group LRs); gold-concept recall 0.005 → 0.29;
routes/image 64 → 41 → 32; routed names are the image's objects. Table cells, LAR2 vs
backbone / old modules-only / best same-backbone baseline:

| metric | LAR2 | backbone | old GROUND (random router) | best baseline |
|---|---|---|---|---|
| POPE acc | **88.8** | 86.4 | 85.5 | 87.3 (MR-MKG) |
| POPE-adv F1 | **86.1** | 82.0 | 83.0 | 83.8 (KG-RAG) |
| POPE-rand / pop F1 | **91.2** / 86.1 | 88.0 / 84.1 | 90.0 / 84.7 | 90.9 / 86.2 |
| MMHal | 4.06 | 3.76 | 4.18 | — |
| CHAIR_s / CHAIR_i | 33.0 / 16.1 | 31.6 / 16.0 | 33.2 / 16.4 | — |
| AMBER-d F1 | 86.5 | 86.8 | 88.5 | 88.0 (MR-MKG) |
| GQA / SQA / MMMU | 59.7 / 88.3 / 52.8 | 57.8 / 87.9 / 52.7 | — | 62.8 / 93.3 / 54.0 (GROUND-TL) |

LAR-v1 was consistent over 3 seeds (POPE-adv +2.5/+0.4/+0.7 vs backbone; AMBER −0.6/−0.1/
−0.6). The residual AMBER gap is *existence recall* (LAR2 89.7 vs backbone 91.2; old
GROUND 94.1): the old row's AMBER lead was a yes-shift from a random router, LAR's
correction shifts toward "no" — the same calibration that wins POPE-adv hard negatives.
Every other AMBER sub-task is at or above the backbone.

**Structure is still not load-bearing.** LAR shuffled-ontology control (seed 0): POPE-adv
0.849 / GQA 0.592 / Concept-F1 0.041 vs LAR 0.845 / 0.591 / 0.042. An ontological
visual-verification signal (entail/disjoint support of the queried concept from the
anchored vis_router) is at chance (AUC ≤ 0.60; shuffled ≥ real). The gains come from
**grounding** (lexically-anchored routing + abstaining correction), not from T-Box
geometry. CRD's disjointness penalty only acts at scene scope, where it trades +3.0
CHAIR_s for +6.5 OCR-in; entity scope (correct DL semantics) ≡ no CRD. CCR ≡ 0 for LAR/LAR2
(function-word targets + membership trained only at answer positions) → LAR3 (3.5.0).
Merged-backbone variant LAR-TL tracks GROUND-TL (POPE-adv 0.825, GQA 0.620): the
task-LoRA merge ceiling holds even with a real router.

**Table V after 3.5.x (assertion confirmation, inference-only).** Routing was faithful to
the logit-lens anchor but every routed token had been treated as an *assertion*, so
articles ("a"), prompt words ("image") and first-token collisions ("andes" ← " and") filled
the prefix set and made every generation uncertifiable. With 3.5.3 (a concept is asserted
only when its full name is emitted, stoplisted lexicon entries excluded):

| checkpoint | Concept-F1 | assertions/img | micro-P | micro-R |
|---|---|---|---|---|
| deployed v2 router | 0.0004 | 64.0 | 0.000 | 0.005 |
| LAR2 s0 / s1 / s2 | 0.117 / 0.122 / 0.129 | 8.9 / 8.8 / 8.6 | 0.079 / 0.080 / 0.086 | 0.22 / 0.24 / 0.25 |
| LAR3 s0 | 0.117 | 8.8 | 0.078 | 0.22 |

Assertion sets are objects and attributes (breakfast → *plate, side, bacon, breakfast*;
surfer → *man, shirt, head, arm, board, ocean, watch, bracelet, tattoo*). Concept-F1 is
still bounded by the 80-category COCO reference (every correct non-COCO object counts as a
false positive). Per-assertion box membership at margin 0.05 (pre-3.5.1 runs, over all
routed tokens): deployed 0.000, LAR2 0.014, **LAR3 0.086** — the all-mention membership pull
(3.5.0) is the only LAR2/LAR3 difference and it raises membership 6×. CCR is a conjunction
over ~9 assertions per caption (≈ pᵏ), so it remains ≈ 0 unless membership becomes very
reliable; Table V reports CCR together with the per-assertion pass rate. LAR3 is the
config being scaled to 5 seeds.

### D5 — Table VI LLaVA-1.5 + GROUND GQA = 0.1% is a generation-stopping bug
LLaVA+GROUND emits a correct first token then rambles (no clean EOS), so GQA
exact-match scores ~0. POPE-adv (80.4), MMMU (36.4), OCR-held (99.8) are
sane; only terse-answer benchmarks collapse. DIAGNOSIS (updated): NOT a decoding-config or CRD issue — disabling CRD
does not fix it (GQA still 0.0, same ramble). GROUND's OMP/AGCA corrections,
tuned on Qwen2.5-VL, perturb LLaVA-1.5's hidden states enough to collapse its
EOS behaviour on terse-answer tasks. The modules do NOT transfer to a second
backbone for generation control without per-backbone retuning. Implication:
the Table VI "backbone generality" claim is weaker than hoped — POPE/CHAIR/
MMMU/OCR cells for LLaVA+GROUND are sane, but QA generation is degenerate.
Reported honestly; a faithful LLaVA+GROUND row needs OMP/AGCA retuning for
LLaVA (significant work, not attempted). Marked degenerate, not fixed.

## LAR v3.5 at 5 seeds (2026-09-17 23:05) — like-for-like verdict

All five LAR2 seeds (s0–s4; s3/s4 recovered after the co-tenant incident) gated with
3.5.3 markers. Rendered by `scripts/manuscript_tables.py`; every cell traces to
`$GROUND_RESULTS/E15/E15_ground_lar2_*_s{0..4}`. Mean ± std over 5 seeds.

| Metric | LAR v3.5 | Qwen2.5-VL-7B | v2 rand-router | best reference |
|---|---|---|---|---|
| POPE-rand F1 | 88.5±2.1 | 87.0±1.4 | 88.8±1.0 | 90.0 (KG-RAG) |
| POPE-pop F1 | 86.9±0.9 | 85.8±1.5 | 87.1±1.3 | 87.6 (GROUND-TL) |
| POPE-adv F1 | 87.7±1.6 | 86.3±2.8 | 87.6±2.3 | 87.6 (VCD) |
| CHAIR_s ↓ | 33.9±2.0 | 33.4±2.1 | 34.4±2.8 | 17.6 (OPERA) |
| CHAIR_i ↓ | 16.9±0.8 | 16.8±0.7 | 16.9±1.0 | 12.3 (OPERA) |
| AMBER F1 | 87.4±0.8 | 87.4±0.5 | 88.3±0.5 | 88.3 (v2) |
| MMHal | 4.1±0.0 | 3.8±0.0 | 4.1±0.1 | 4.1 |
| A-OKVQA | 88.2±0.6 | 88.5±0.3 | 87.9±0.3 | 88.5 (backbone) |
| OK-VQA | 71.0±2.7 | 71.7±2.7 | 70.7±2.1 | 75.3 (MR-MKG) |
| GQA | 60.4±0.6 | 60.2±1.4 | 61.4±0.8 | 63.5 (MR-MKG) |
| ScienceQA-IMG | 88.4±1.3 | 88.2±1.4 | 88.6±1.2 | 93.7 (MR-MKG) |
| MMMU | 52.2±0.4 | 52.7±0.0 | 53.0±0.8 | 54.5 (GROUND-TL) |
| MuSLR | 59.6±0.4 | 58.9±0.4 | 59.0±1.2 | 66.6 (GROUND-TL) |
| OCR-in | 32.3±1.4 | 30.9±1.7 | 37.4±1.7 | 56.2 (OPERA) |
| OCR-held | 99.4±0.3 | 99.3±0.3 | 99.3±0.5 | 99.7 (OPERA) |
| CCR | 0.0 | n/a | 0.0 | — |
| Concept-F1 | **12.3±0.7** | n/a | 0.0±0.0 | — |

**Verdict.** The mechanism now demonstrably routes (Concept-F1 12.3 vs 0.0 on every seed),
but routing does not move any downstream metric beyond seed noise: LAR v3.5 is within 1σ of
the backbone on all 15 task metrics, leads it on POPE (+1.5/+1.1/+1.4) and MMHal (+0.3),
and trails it slightly on A-OKVQA/OK-VQA/MMMU. It does **not** lead the field: POPE-rand
(KG-RAG), all reasoning benchmarks (MR-MKG / GROUND-TL), CHAIR and OCR-in (OPERA) remain
deficits. The 3-seed impression "leads every reference on POPE" did not survive seeds 3–4.
Against the v2 random-router row LAR is ≈ equal (POPE-adv +0.1, CHAIR_s −0.5, GQA −1.0,
AMBER −0.9, OCR-in −5.1): a working router and a random one produce the same downstream
numbers, which is the strongest evidence yet that the T-Box structure is not load-bearing
in this architecture (D6/D7). Table VII on the LAR row (shuffled control s1–s4, component
ablations) lands overnight and is the hard-stop test.

Phase-4 status: Rounds A (bugs: harness, random router → LAR), B (per-group LRs, CRD scope,
stoplist, assertion confirmation) and C (LAR itself; entity-scoped CRD; AssertConfirm) are
exhausted on the routing deficit. Remaining deficits are method-level and are documented
here per Phase-4 exit (b); the manuscript's contribution is reframed around single-pass
cost (Table XI), calibration/consistency, and the honest negative result on certification.

## Table XVII — cross-domain medical VQA (2026-09-26): three rounds, deficit remains

**Deficit.** GROUND-X with a medical T-Box: VQA-RAD 55.6 vs backbone 56.3; SLAKE 52.9 vs
backbone 53.0 and OPERA 54.4 (best baseline). No difference is significant.

**Round A — bugs (prediction diffs vs the backbone, seed 0).** GROUND answers differently on
only 13/451 VQA-RAD and 20/1,061 SLAKE questions. Two causes: (i) the claim path flips correct
"yes" answers to "no" on existence questions (weak radiology evidence: lens DEV AUC 0.79 vs
0.95 on COCO); (ii) AGCA (λ = 0.5) alters ~11 non-existence answers per seed, net ≈ 0. No
parsing, prompt or truncation fault found; the backbone and GROUND share the harness exactly.

**Round B — hyperparameters (DEV only).** AGCA λ on `slake_dev` (SLAKE validation, 1,053 Qs,
image-disjoint from test): 0.5 → 54.32, 0 → 54.23, backbone 54.04 → deployed value kept. The
fusion weights are refit on DEV each round; λ, top-k, β₀ are flat on COCO DEV (Table X).

**Round C — method.** Trained the method's own RegionHead as the evidence source, initialised
at the lens, on SLAKE TRAIN supervision (mask positives, human yes/no, cross-location
negatives; `scripts/train_med_region_head.py`), early-stopped on held-out English SLAKE-val
existence questions + clean VQA-RAD rows. Held-out AUC 0.704 → 0.908; fusion refit on the
same held-out rows: LM-only 0.735 → fused 0.790. On TEST (5 seeds) the configuration does not
move: SLAKE 52.9–53.0, VQA-RAD 55.2–56.1. Its claim-path flips are a coin toss on SLAKE (6
right vs 7 for the backbone on the 13 changed answers) and all wrong on VQA-RAD (different image
source; the head is SLAKE-trained). The held-out gain was optimistic: the same 162 rows chose
the head's epoch and fitted the fusion.

**Why the deficit is structural.** The claim path covers existence questions only — 15% of
SLAKE test (159/1,061) and fewer on VQA-RAD; every other answer is the backbone's. OPERA's lead
on SLAKE comes from Organ questions (167 vs 144 of 253 correct), which the claim path does not
address. Even perfect existence evidence could add at most the 40 existence questions the
backbone misses; realised evidence is far from that on test.

**Not done, deliberately.** No test-set selection of any setting; no change to scoring or
splits; no dropping of the question types GROUND cannot help with. The table reports GROUND
below the backbone and OPERA, with the reasons above.

### Round D (2026-09-26, user asked to continue) — resolved on SLAKE, tie on VQA-RAD
Cross-fitted fusion DEV (1,018 out-of-fold SLAKE-train rows) + METHODOLOGY 4.2.4 abnormality
claims + a fix (the existence fusion had been fitted at λ=0 but deployed at λ=1). SLAKE test
54.5±0.1: best in the table, +1.5 vs backbone (Holm p .008), +0.1 vs OPERA (n.s.). VQA-RAD: DEV
gate disables the claim path (28 vs 33/45) and AGCA (55.04 vs 54.90) → 56.1, tie with the backbone
(−0.2, 4/451 answers differ). Remaining deficits: VQA-RAD −0.2 (n.s.) and ScienceQA vs MR-MKG.
