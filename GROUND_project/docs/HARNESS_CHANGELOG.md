# Evaluation Harness Changelog

Rule R3: evaluation code is frozen against optimization. Any change to `ground/eval/` is
recorded here, applied to **all** methods, and followed by re-running every affected method.

The `Before/after seeing GROUND's score?` column exists because a harness change made after
seeing results is a different epistemic object from one made before, even when the change is
correct. Record it honestly; a reviewer who finds this file will trust the paper more, not less.

| Date | Change | Reason | Methods re-run | Before/after seeing GROUND's score? |
|---|---|---|---|---|
| | | | | |

## 2026-09-04 — v2 harness initial protocol (pre-E02 sign-off; discovered before any GROUND v2 score existed)
- MMMU/MC parsing rewritten: bare letter, punctuated letter, "answer is X",
  exact/unique option-text match; ambiguity → unparsed (counted, reported).
  Reason: v1 parse put LLaVA-NeXT below chance (17.7 < ~25 on 4-option MC).
- GQA switched to official strict normalized exact-match. Reason: v1 relaxed
  substring matching inflated GQA ~+10 for every method.
- OK-VQA switched to official VQA soft accuracy min(hits/3, 1) over the
  10-annotator list. Reason: v1 used first-answer relaxed containment.
- POPE now reported per split (rand/pop/adv) F1 + accuracy. Reason: v1 pooled
  the three sampling regimes; adversarial is the primary metric.
- Every model evaluated through ITS OWN chat template via
  processor.apply_chat_template. Reason: v1 fed llava-next a llava-1.5-style
  prompt (suspected cause of its collapse).
All changes apply to every method identically; no GROUND-v2 number existed
when they were made.
