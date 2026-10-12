# GROUND V1 — final summary (2026-10-12)

**Deliverable:** `paper/FINAL_GROUND_V1.pdf` (no appendix; about 29 pages). It is built by `code/v1_build_paper.sh`, and every number in it is a macro generated from `results/TABLE_DATA/*.json`.

**Independent reviews:**
- Preliminary draft: 2/5 (`reviews/V1_NAACL_REVIEW_preliminary.md`).
- Final draft: 2.5/5, borderline Findings, confidence 4 (`reviews/V1_NAACL_REVIEW.md`, with the fixes applied afterwards).
- The 4/5 target was **not** reached. The remaining blockers are scientific (thin method novelty once a strong compiler gets the same evidence; no user-authored ontology; a benchmark that is insensitive to compilation errors) and are not presentational.

## What the evidence now supports
1. Answering with the ontology in context is unreliable.
   - Per-leaf decisions over compiled leaves beat in-context answering by 7–14 points on o1/o2/WordNet (all CIs exclude 0).
   - The gap persists with an instruction-strengthened prompt, with direct multimodal CoT (7B), and with a 4.5× larger MLLM in context (which narrows it to 3.4 points on o1).
2. Name effects are causal (rules, images and gold held fixed).
   - Neutral renaming moves B1-c error by +1.7 to +4.0 points (3 draws).
   - Misleading names add +30 to +36 points (5 draws, two name types). The errors are mostly false "no", with false "yes" rising for frequently present names.
3. With identical evidence, a 32B chain-of-thought compiler is **equivalent** within 1 point on 5 of 6 flat splits. No difference is significant at the category level.
4. Boolean scene concepts:
   - The strongest compiler writes wrong formulas for 7/27 concepts.
   - Its accuracy is 1.5 points lower: significant over images, borderline over categories.
   - In-context answering is 13–20 points lower.
5. Compiler stress test: 32B-CoT silently compiles 4/9 invalid definitions and drops out-of-vocabulary members without comment.
6. Missing coverage: UNKNOWN cuts unjustified negatives from 14.7% to 0.1% at 30% missing leaves (coverage 39%). At matched coverage a confidence abstainer is about as accurate.

## Harness bugs found and fixed (all raised baselines; all logged)
- The B2 member-list parser matched multi-word classes by their last word.
- The Boolean formula normaliser (LaTeX, code fences).
- The Boolean CoT token budget.
- Direct-CoT truncation (the 32B part is still pending).

## Not completed
- VL-32B on Open Images, the 32B direct-CoT truncation re-generation, and two 7B truncation retries are queued in vn89. They are blocked because another user's jobs occupy GPUs 8 and 9.
- No user-authored ontologies (would need a human study).
