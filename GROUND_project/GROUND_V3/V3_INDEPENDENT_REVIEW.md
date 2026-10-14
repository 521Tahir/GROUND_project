# Independent review of GROUND V3 — final round (8-page build of 2026-10-14 ≈11:50 UTC)

Third independent reviewer agent (read the PDF, LaTeX, JSON, protocol, cost file, code and GPU scripts; re-ran the 37 tests and the number verifier; ran one new analysis). This file does **not** award a target score; it records the reviewer's calibrated assessment and the changes made afterwards.

## Scores (ARR)
- Soundness 3.5 — confirmatory claims well supported; numbers trace exactly to JSON; guarantees proved and tested. Held back by an uncached in-context cost baseline, a small/weak CoT reasoning-only run, and stale statements.
- Excitement 2.5 — careful, honest certificate/determinacy layer, but synthetic COCO templates, generated ontologies, one model family; WMC and an LLM-translator variant are as accurate or better; techniques are known.
- Overall 3.0 (solid Findings, borderline main). Confidence 4.
- Reviewer's ceiling without new human-authored data: ≈3.5; 4.5 "not realistic" without human-authored ontologies/gold, an NL-policy setting, non-Qwen models and a fair cost comparison.

## Findings and what was done
| # | Finding | Action |
|---|---|---|
| 1 | Cost comparison unequal (B1-c re-encoded the image per question; no memoisation) | **Fixed**: new equal-caching measurement `oc_v3_cost_fair.py` (same process, same questions, cached prefix + memo). Result: in-context is cheaper on every workload; the 3.7×/23× claims were removed from both papers; efficiency is no longer claimed. The 20-image run was blocked by other users' GPU memory (OOM, re-queued as V3CF2); the paper reports the 2-image smoke measurement, labelled as indicative, until it completes. |
| 2 | Accuracy story close to expected; distinctive parts give guarantees, not accuracy | Framing kept honest; hybrid (certified determinate + probabilistic UNKNOWN) recommended for deployment; title changed to lead with determinacy/certificates. |
| 3 | CoT reasoning-only under-powered; truncation count inflated | Truncation recounted with the tokenizer (0 / 2 at budget, not 25); determinacy split added as a committed analysis (`v3_posthoc5.py`); run labelled indicative (200/benchmark, 4-bit, not reasoning-tuned). A reasoning-tuned model is not available locally. |
| 4 | Ecological validity (single model family; templates; no human data) | Stated as the main limitation; not fixable without new data / new model downloads. |
| 5 | Stale statements (Limitations misleading names; 400–800; Kleene PartialMix answer; budget count) | Fixed in both papers. |
| 6 | Wall-clock acquisition saving lacks an interval | Bootstrap CI over images added. |
| 7 | Verifier independence slightly overstated | Wording changed to "shares no compiler or SAT code". |
| — | Page limit (one Conclusion line on p. 9; verifier tolerance) | Tolerance set to zero; conference build verified (Conclusion ends on p. 8). |
| — | Duplicate B2 row; Fig. 2 hidden series; "+3.4 behind" | Fixed. |

Earlier rounds: `V3_INDEPENDENT_REVIEW_ROUND1.md` (2.5), `V3_INDEPENDENT_REVIEW_ROUND2.md` (3.0).
