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
ADR-004 avoids. **No single GROUND config is best on every column.**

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
