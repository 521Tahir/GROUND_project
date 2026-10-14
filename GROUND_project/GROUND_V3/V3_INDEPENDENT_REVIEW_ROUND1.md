# Independent review of GROUND V3 — round 1 (draft PDF of 2026-10-14 07:08 UTC)

Produced by an independent reviewer agent that read the PDF, the LaTeX, the result JSON, the frozen protocol and the code, re-ran the 35 tests, and was instructed not to inflate scores. Recorded verbatim in substance; the authors' responses and the resulting changes are in `V3_INDEPENDENT_REVIEW.md` (round 2).

## Scores (ARR scale)
- Soundness 3.0 — pre-registered claims supported and numbers largely match the JSON, but the strongest claims hold largely by construction, key baselines (probabilistic logic, reasoning-only) were missing, Theorem 4 overstated what the verifier checks for UNKNOWN certificates, and some PDF numbers were stale.
- Excitement 2.0 — careful, honest system, but the V3 additions change ≈1 answer, techniques are standard (two-SAT supervaluation, certifying-algorithm pattern), benchmarks are synthetic COCO templates with nonce names and little language component.
- Overall 2.5 (borderline Findings). Confidence 4.

## Weaknesses (as raised)
1. Headline accuracy wins hold largely by construction; exact SAT / proof-guided / closure binding change ≈1 PartialMix answer; confirmatory family tests "easy" hypotheses. Fix: reframe; promote the status-aware control and Kleene ablation; show a regime where exactness matters.
2. Missing baselines: (a) probabilistic logic / weighted model counting on calibrated leaf probabilities; (b) an (M)LLM given GROUND's own leaf decisions as text (reasoning-only); (c) B2 compilers on PartialMix; (d) stronger MLLMs on V3; (e) standard sequential-testing / information-gain acquisition orders.
3. B2 comparison is a category mismatch (formal T-Box vs NL rendering); either drop "strongest competitor" or run the NL setting for GROUND too.
4. Ecological validity: nonce concept names undisclosed; B0 uninformative; misleading-name motivation untested on V3; open/closed by hash; only real ontology is flat; Retail-OPEN loss to trivial conversion should be in the main text; no human validation.
5. Theorem 4 overstates the verifier: for UNKNOWN certificates the `known` records are not compared with the store; closure hashing is shared with the producer; stale docstring.
6. "The proof-guided leaf always exists" is not what Lemma 3 says (the differing variable may be an external name; fallback).
7. Acquisition is a simulation; wall-clock value unmeasured; cost cells TBD while Limitations already make a cost claim.
8. Self-containedness: guarantees "carried over from V2" without proof; V1/V2 review-history framing.
9. Venue fit / novelty: little natural language; components standard (thorough semantics in 3-valued model checking, certifying algorithms).

## Spot-check findings
- All Table 1/2 numbers, Holm p-values, acquisition numbers, exact-compat counts, certificate and real-version counts match the JSON.
- MLLM-only post-hoc result computed but not reported.
- Direct-CoT subset is 799, text says 800.
- "31% fewer than querying every class" is wrong (every leaf of the formula).
- Certificate timings in the PDF were stale relative to the latest JSON; §3 vs §5.5 timing statements inconsistent.
- "V3 reproduces V2 exactly" must be qualified (ablation/m7 cells differ, no answer affected).
- Table 1 rows not labelled (a)–(d); Kleene-only row lacks a not-pre-registered marker; p = 0.0001 is the bootstrap floor (report as < 10⁻⁴).
- Figure 2 legend overlaps data; Figure 1 feedback arrow crosses the Compilation box.
- Missing related work: 3-valued / thorough model checking, OWA/CWA in DLs, stochastic Boolean function evaluation, probabilistic logic programming, VQA abstention.
- Page limit: the build reviewed had the Conclusion on page 9.

## What would be needed for 4.5 (reviewer's list)
Human-authored ontologies with human three-state gold; an end-to-end NL-to-ontology pipeline; probabilistic-logic and reasoning-only baselines; stronger MLLMs; a regime where exactness/acquisition matter with measured wall-clock savings; the technical fixes above. The reviewer judged 4.5 realistic only if these produce clear wins.
