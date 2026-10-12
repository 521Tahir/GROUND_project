# Independent NAACL review of GROUND V1 (Agent H, final; PDF of 2026-10-12 19:16 UTC)

Overall 2.5/5 (confidence 4). Fixes applied afterwards are listed at the end of this file.

I reviewed the full paper (29 pp.) and checked its claims against `GROUND_V1/results/TABLE_DATA/*.json`, `GROUND_V1/code/*.py`, the vNext scripts and the vNext `ontocontrol/*.json` files. I modified no files and wrote nothing to disk.

# ARR Review: "Answering Under User Ontologies: Compile-then-Verify Grounding for Multimodal Language Models"

## Scores
| Dimension | Score |
|---|---|
| Originality | 2 |
| Technical soundness | 3 |
| Methodological rigor | 3 |
| Experimental design | 3 |
| Statistical reliability | 3 |
| Reproducibility | 4 |
| Significance | 2 |
| Clarity | 2 |
| Reviewer excitement | 2 |
| **Overall (ARR)** | **2.5** (borderline Findings; not main conference in its current form) |
| Confidence | 4 |

## (a) Summary of contributions
1. **Task.** A formal statement of "ontology-conditioned grounding" for yes/no presence questions about user-defined categories. It separates three error notions: ontology error, prior-consistent error (observational) and name-attributable change (interventional, measured by consistent renaming with a neutral control).
2. **Method (GROUND-ONTO V1).**
   - The fragment is unions plus add/remove edits over pairwise-disjoint leaves (COCO-80 or LVIS-866). A DFS closure compiles each concept to its leaves and returns OK, PARTIAL or INVALID.
   - Per-leaf presence evidence comes from Qwen2.5-VL-7B yes/no margins, optionally fused with the GROUND region lens, plus OWLv2. It is calibrated on DEV ("A4") and cached per image.
   - The decision is the max over compiled leaves, giving YES (with a witness leaf), NO, or UNKNOWN.
   - A scene-level Boolean extension uses fuzzy min/max with ¬p = 1−p, plus Kleene logic for missing evidence.
   - Propositions P1–P8 cover these properties.
3. **Benchmark (ONTOCONTROL).**
   - o1 and o2: generated nonce/redefinition ontologies, with neutral, misleading-absent and misleading-present renamings and four rule-wording variants.
   - WordNet with edits; the Open Images hierarchy (21 categories); LVIS with per-question definitions; o1-Bool (27 scene concepts); and a 30-concept compiler stress set.
4. **Comparisons.** In-context rules (B1) and the exact member list (B1-c); LLM compilers B2 (7B, 32B, 32B-CoT) scored with identical evidence; direct multimodal CoT (7B, 32B); VL-32B in context; and a cost model.
5. **A separate system.** The trained "GROUND MLLM" is also reported on POPE, CHAIR, AMBER, MMHal and reasoning benchmarks (§8.3, Tables 12–18).

**Headline finding, stated honestly by the authors:** a 32B CoT compiler given the same evidence matches GROUND-ONTO within about 1 point on 5 of 6 splits. What remains is name invariance (by construction), refusal of malformed definitions, UNKNOWN under missing evidence, Boolean formula correctness (20/27 for the strongest compiler), and amortised cost.

## (b) Strengths
- **Unusually candid framing.** The paper concedes no accuracy advantage over a strong prompted compiler (§12, §13). It discloses a harness bug found after seeing GROUND's scores, which raised the baselines (§6). It discards a misleading-name variant that favoured the method.
- **Clean interventional design.** The renaming experiment holds rules, images and gold fixed, includes a neutral-renaming control and several independent draws (Tables 19–20). The finding that B1-c error rises by +30.4 to +35.6 points under misleading names, against +1.7 to +4.0 under neutral names, is the most interesting result in the paper. The gold-yes/gold-no split (Table 20) is a good diagnostic.
- **Fair "who compiles" comparison.** B2 rows receive exactly the same calibrated evidence and decision rule. Table 5 decomposes the discordant pairs, and checking `paired_vs_compiler.json` confirms the counts (o1: 3130/8/2/131).
- **Statistics go beyond the norm.** Image-clustered paired bootstrap, exact McNemar, Holm correction, a two-way image×category bootstrap and TOST equivalence.
- **Engineering hygiene.** Every number is a macro generated from JSON, scripts and harness changelogs exist, and DEV/TEST discipline is applied to the aggregation choice. Open Images serves as an untouched check of the A4 selection.
- **The 32B direct-CoT truncation is mostly handled honestly.** It appears in parentheses, is marked ‡, is "not compared", and is excluded from Table 19. Under greedy decoding only truncated (currently wrong) items could change on a longer budget, so the lower-bound logic is valid. `compute_matched.json` shows 277/800 unparsed, which matches "a third".

## (c) Critical acceptance concerns (ranked)

**1. The core accuracy contribution reduces to known ideas plus a trivially exact closure.**
- Per-concept decomposition followed by max-aggregation is CHiLS / VisProg / ViperGPT; the paper admits the aggregation step is not new (§2).
- The fragment is set algebra over a DAG of disjoint leaves. Algorithm 1 is a memoised DFS, and P1–P5 and P7 are near-tautological ("Immediate", "Fréchet and Boole", short-circuit evaluation). No DL reasoner (ELK, owlready, HermiT) is used; "the reasoner" is the authors' 66-line `code/v1_fragment_compiler.py`.
- Once a strong compiler is given the same evidence, accuracy ties (Table 4). What remains specific to symbolic compilation is:
  - name invariance, true by construction (P3, which the authors themselves call "verification of the implementation, not an empirical finding");
  - refusal on 9 invalid definitions;
  - "no omissions", also true by construction;
  - an edit-cost advantage the paper calls "small in total GPU time" (§12; Table 28: 16,354 vs 15,091 GPU-s).

  This is thin for a main-conference method paper.

**2. Benchmark circularity and weak ecological validity.**
- The o1/o2 gold member lists are produced by the same set-union logic as the compiler (`build_ontocontrol.py` stores `compiled` closures). S1 "reproduction 29/29" is therefore guaranteed.
- No user-authored ontology exists (conceded). The motivating use cases (product taxonomies, policies) are never evaluated.
- All COCO splits (o1, o2, WordNet, Open Images, o1-Bool) share the same 300 TEST images. o1 and o2 are two seeds of one generator, and the "misleading" splits reuse the same categories and images. "Five of six splits" are therefore far from independent.
- Open Images (21 categories) has no conflicts and does not discriminate: even B2-32B without CoT reaches 95.8%, identical to V1 (Table 1).
- **The benchmark is insensitive to compilation errors.** On o1, 19% of TEST questions (623/3271) use a non-exact CoT list (`paired_vs_compiler.json`: `questions_with_exact_cot_list` 80.95%), yet only 10 answers differ. Images rarely contain the omitted leaf. "Tie" therefore partly reflects benchmark insensitivity rather than true equivalence.

**3. The LVIS split is constructed from gold, per image, adversarially.**
`build_ontocontrol_lvis.py` builds each question's definition from that image's verified present/absent leaves. "Conflict-no" names a category after a present object and defines it by absent ones. The §7.4 claim "In-context answering fails at this scale" is not supported:
- On non-adversarial LVIS families, B1 is close: custom 92.9 vs 94.2, depth-2 83.1 vs 93.0.
- The collapse is on the adversarial name-conflict family, not on vocabulary scale.
- B1 also beats GROUND-ONTO on WordNet recall (98.9 vs 93.7).

**4. Post-hoc analysis and test reuse.**
- §5 says "TEST is used once", but §6 and §13 admit that earlier versions reported TEST results.
- V1 (A4) itself was designed after A0 TEST results were known.
- 32B/CoT baselines, renaming draws, the Boolean extension, the stress set and the equivalence analysis were all added after seeing results.
- The TOST margin is called "pre-stated" (§6), but `code/v1_equivalence.py` says it was "added after the preliminary review", by which point the differences (0.10–0.55) were known. A 1-point margin is large relative to the ~4% error rate (about 25% relative error).

**5. Incomplete runs.**
- Table 8 has TBD for every VL-32B row on Open Images.
- Direct CoT 32B has no usable result, so the intro's "direct multimodal CoT with 7B and 32B MLLMs" (§1, contribution bullet 4) overstates what was delivered.
- Captions of Tables 19 and 21 still carry "TBD: run not finished", and Table 28's caption references "unit not yet measured".

**6. Selective reporting in the scale comparison (§7.5).** The text reports that VL-32B B1-c reaches 71.9% on prior-conflict questions. The same JSON (`compute_matched.json`, o1, n_conflict = 32) shows:
- VL-32B B1 (rules in context) reaches **90.6%** on conflicts;
- VL-32B direct CoT reaches **96.9%** on conflicts even with a third of its outputs truncated, versus GROUND-ONTO V1's 93.75% on the same 32 questions.

Neither is mentioned. These undercut Finding (ii) in §1, "this, not model scale, is the decisive ingredient", at least for prior conflicts. With n = 32, any conflict-accuracy statement on this subset needs its n and a CI.

**7. Prop. 8(C) is not correct as stated for the implemented rule.**
- The Boolean decision is `fz(φ, p) > t` with ¬p = 1−p and a per-method DEV threshold t (`code/v1_bool.py`, `fz` and `pred_formula`).
- If "leaf decisions" are ŷ = 1[p > τ] as in P2, then `1 − p > t` is equivalent to `¬(p > t)` only when t = 0.5. For example, with t = 0.3 and p = 0.4 the leaf is decided present, yet ¬has evaluates true.
- So "with exact leaf decisions the answer equals the gold answer" holds only when probabilities are already 0/1 or t = 0.5.
- The Kleene experiment instead thresholds leaves at 0.464 and evaluates crisply. That is a different decision rule from the main Table 6 system: crisp closed-world accuracy at ρ = 0 is 92.0 vs 94.3 fuzzy (`bool.json`).

**8. The cost model is internally inconsistent, which weakens the "efficiency" claim.**
- §10 measures a 7B image prefill at **2.61 s**; Table 29 reports backbone prefill at **200.6 ms**.
- The 4-bit VL-32B in-context question, image included, costs 0.53 s/q, which is cheaper than the 7B B1-c pipeline (Table 28 workloads 1 and 3). That is implausible.
- VL-32B B0 (shortest prompt) costs 1.43 s/q vs 0.54 for B1 (Table 8), which looks like a warm-up artefact.
- Direct CoT 7B is 5.94 s/q in Table 8 but 5.15 s in §10 and Table 28.
- The crossover claims (3/11/33 ontologies) depend directly on t_pre and t_leaf.
- The 32B direct-CoT unit (13.49 s) was measured at the truncated 320-token budget, so it underestimates cost. This is not flagged.

**9. Two papers in one.** §8.3 and Tables 12–18 (9 pages of material) concern a different system that the paper shows is not needed for ONTOCONTROL. Its own data also show the trained system's T-Box component is inert:
- Table 18: "vs GROUND w/o T-Box reasoning", all four POPE metrics p_Holm = 1, Δ ≤ 0.43;
- "vs generic write-back": Δ +0.00;
- Table 15: "random geometry RETRAINED" equals the earlier runtime (89.1 vs 89.1).

The prose never states this. Either drop §8.3 or say it plainly.

## (d) Factual errors, inconsistencies and overclaims

1. **§8.1, sequential evaluation.** The text says "35% fewer … and 34–38% fewer on the other splits." Table 10 gives Open Images 4.02 / 5.91, which is **32%** (`v1_numbers.tex`: `\aOpenImagesSaving{32}`). The range macro skips Open Images. `CHANGELOG_V1.md` even records a correction to "32–35%" that did not reach the paper.
2. **§6, harness disclosure.** "Every COCO-vocabulary compiler result in this paper … uses the fixed parser" is false for:
   - **Table 27** (B2 column) and **Fig. 7 right panel**: from `ontocontrol/NOISE_ROBUSTNESS.json`, dated 10-11, before the reparse at 10-12 09:55. That script loads `llm_compiled{sfx}.json`, and 5 of 36 7B lists changed with the fix (trelk, hux, wug, yerk, control:food).
   - **§11** "83.4% for GROUND-ONTO vs. 78.5% for the best baseline on o1": from `VISUAL_UNCERTAINTY.json`, dated 10-10. It uses pre-fix B2-7B and the A0 rule, n = 223, and its "best baseline" excludes B2-32B-CoT.
3. **§8.2, "Not one backbone".** "compiled leaves lead the best same-backbone baseline by 6.7 and 7.4 points". In `GENERALITY.json` and `scripts/oc_generality_analyse.py`, the candidate baselines are only B0, B1-c and B2 with the **7B** compiled lists. B1 (rules) and B2-32B-CoT are excluded, and the latter ties on Qwen. "Best" should read "best among B0, B1-c and B2-7B".
4. **§7.1, Open Images gap.** "+5.53 … against B1-c" is the larger of the two gaps. B1 is the stronger baseline there (91.0 vs 90.3), so the gap to the best in-context baseline is about 4.8.
5. **§7.1, strengthened prompt.** "29.6 points ahead under misleading names" is the gap to strengthened B1-c (66.4). The best strengthened baseline is B1 at 66.8, a gap of **29.13** (`strong_prompt.json`, `onto_minus_strong`). The strengthened prompt also raises B1's misleading-name conflict accuracy from 25.8 to 49.2. That is not discussed.
6. **§8.1 vs §8.2, OWLv2 compiled leaves.** The same configuration is reported as 85.9% (o1) / 91.8% (WordNet) in Table 1 and §8.1, but 86.2% / 91.9% in §8.2. These come from two different pipelines (`v1_numbers` vs `acl_numbers`).
7. **§9.1.** "Their error rises only under misleading names" holds for o1 only. On o2 under *neutral* renaming, B2-7B error rises +5.67 [+4.56, +6.77] and B2-32B +0.99 [+0.48, +1.52] (Table 19).
8. **§11 and §12.** "every one of its incorrect lists is an omission, never an addition" / "No silent omissions …, the only error type the strongest compiler makes". Table 23 shows B2-32B-CoT with **1 addition** on inherited removals, and §7.3 shows 7/27 wrong Boolean formulas. The claim holds only for the o1/WordNet main lists.
9. **§7.3 and Table 6.** "Without reasoning, the 32B and 7B compilers produce 8/27 and 1/27 correct formulas." `bool.json` shows the 7B compiler's output was **parseable for only 2/27** concepts (32B: 24/27). The 7B result is a format failure scored as always-"no" (score −1.0), not a semantic compilation failure. This should be disclosed.
10. **§7.3 nested family.** B2-32B-CoT reaches 94.8 on nested formulas vs 94.5 for V1 (Table 6). The compiler wins that family, which the text does not mention.
11. **Abstract, "0.1% vs. 14.7% at 30% missing evidence".** The abstract omits that three-valued coverage is then **39.2%** (Table 24).
12. **§9.3, abstainer comparison.** The text says the confidence abstainer is "about as accurate (95.4% and 94.6%)", quoting only ρ = 0.1 and 0.3. At ρ = 0.05 the abstainer is clearly better: 97.3 vs 95.6 (Table 24).
13. **§9.3, "unjustified no".** At ρ = 0 both rules show 1.4%, which is ordinary visual false negatives. The abstainer's 2.0% and 1.3% mix visual and coverage errors, so "asserts absence it has not observed" is not isolated.
14. **§6 vs `code/v1_equivalence.py`.** The paper calls the TOST margin "pre-stated"; the script says it was added after the review.
15. **Harness disclosures missing from §6.**
    - The Boolean formula normaliser for LaTeX/code-fence output (`v1_bool.py`, comment "2026-10-12 harness fix") is not disclosed.
    - The Boolean CoT budget increase (a `_tok1200` superseded file exists; the paper states 2,400) is not disclosed.
    - Both raised baselines, but they should be stated alongside the parser fix.
16. **Intro and abstract.** "a misleading name turns 852 correct in-context answers wrong". This is B1-c on o1 under one misleading-absent draw, against 109 wrong→correct flips (`v1_numbers.tex`: `\noOneMisBonecWtoC{109}`). State the method and the net figure (743).
17. **Table 27 caption.** It reads "(A0 rule, o1)" but the table contains o2 rows.
18. **§8.3.** "Among nine same-backbone methods" is ambiguous: Table 12 has 10 same-backbone rows.
19. **Table 2 / §7.2 framing.** The text says per-leaf decisions "remove" prior-conflict failures. V1 conflict accuracy on o2 is 87.1 vs 92.9 overall, so the gap is reduced, not removed.
20. **Table 1 daggers vs Table 4.** Table 1's daggers use image-only bootstrap, which the paper itself argues is the wrong unit for the compiler comparison. WordNet and o1-misleading are marked † in Table 1 but are not significant in Table 4.
21. **Table 9 / Fig. 2.** These call the checkpoints "5 seeds", but they share the region lens and differ only in a prefill bias (§6). This is not training variance, and Fig. 2's "(GROUND, 5 seeds)" label overstates it.

## (e) Concrete legitimate improvements that would raise the score
1. **Evaluate on at least one genuinely user-authored ontology**, such as a retail taxonomy or policy document written by people not involved in the work, with human-verified gold. Include realistic errors: ambiguity, overlapping leaves, malformed edits.
2. **Make the benchmark sensitive to compilation errors.** For each category with a wrong compiler list, oversample images containing the omitted or added leaf, or report accuracy restricted to "discriminating" questions (where the true and compiled lists disagree on the image). This turns the 10 discordant questions into a measurable effect.
3. **Finish or remove incomplete runs.** VL-32B on Open Images. Re-generate the 32B direct CoT with a larger budget, or drop it from the claimed comparisons. Remove all TBD text.
4. **Regenerate stale artefacts with the fixed parser:** `NOISE_ROBUSTNESS`, `ROBUSTNESS`, `VISUAL_UNCERTAINTY`, and Fig. 7. Include B2-32B-CoT in the cross-backbone (Fig. 2) and small-object comparisons.
5. **Report prior-conflict accuracy for every VL-32B and direct-CoT row** with n and CIs, and revise Finding (ii) accordingly.
6. **Fix Prop. 8(C).** Either define the leaf decision at t = 0.5, or use the reflected negation 2t − p, or state the condition. Use the same Boolean decision rule in the main table and in the Kleene experiment.
7. **Reconcile the cost units**: 2.61 s vs 0.2 s prefill, 32B cheaper than 7B, 5.15 vs 5.94 s. Re-measure with warm-up excluded and report variance.
8. **Present the equivalence margin as post hoc** and add a sensitivity analysis over margins (0.5 / 1 / 2 points). Report how many categories drive each difference.
9. **Separate the GROUND MLLM into its own paper**, or cut §8.3 to one paragraph that states its T-Box component is inert on POPE.
10. **Strengthen the stress set.** 30 concepts, 9 of them invalid, is too small for the refusal claim. Use hundreds of generated malformed definitions, several prompt variants, and report refusal precision and recall.
11. **Run the in-context baselines on a held-out ontology generator** (different structure statistics) to show the findings are not specific to one generator.

## (f) Presentation issues
- **Length.** 29 pages with no appendix. Acceptable under the stated instructions, but a real ARR submission would need to cut to 8 pages. Most of §8.3, Tables 12–18 and Figs. 3, 4 and 9 should go.
- **Internal labels.** "V1", "A0", "A4", "v4.2.5/v4.2.7", "config A/B", "GROUND-TL", "POES steering", "earlier runtime" are internal project labels, opaque to readers.
- **Undefined terms.** Table 7's "GROUND-ONTO (verify)" vs "(fused)" is never defined.
- **Formatting glitches.**
  - Table 15 has an encoding error ("etaŒ1") and a duplicated label ("GROUND, earlier runtime (earlier runtime)").
  - Table 21's GROUND-ONTO row puts by-construction values in measurement columns; use "n/a (by construction)".
  - Table 27's caption mislabels its contents.
- **Misleading examples.** Fig. 10 contrasts GROUND-ONTO with B2-**7B**, the weakest compiler, which visually overstates the method's advantage. Use B2-32B-CoT.
- **Unclear sampling unit.** The paper switches between "splits", "ontologies" and "benchmarks". Readers should be told plainly that all COCO splits share the same 300 TEST images.
- **Numeric precision.** Precision varies (±0.0, +0.00 [+0.00, +0.00]). Degenerate intervals, such as Open Images in Table 4, should be explained rather than presented as "equivalent".
- **Abstract.** It is dense and mixes three results (32B-compiler tie, Boolean formula errors, missing-coverage rates) without context such as coverage or n.

## Bottom line
This is a careful, honest and well-instrumented study of how MLLMs handle user-redefined categories, and its renaming intervention is a genuinely useful contribution. As a method paper, though, its accuracy claims reduce to a tie with a strong compiler on a synthetic benchmark whose gold is generated by the same closure as the method. Its remaining advantages are largely true by construction or small. It also carries unfinished cells, stale artefacts, a misstated proposition, an inconsistent cost model and an unrelated second system. Reframed as an analysis paper on ontology-in-context failures, evaluated on user-authored ontologies and with the issues above fixed, it could be a solid Findings paper.
---
## Fixes applied after this review (2026-10-12 19:20–19:30 UTC; the review was not re-run)
- (d1) Sequential saving now lists all splits (32–35%).
- (d2) NOISE_ROBUSTNESS, VISUAL_UNCERTAINTY and ROBUSTNESS were regenerated with the fixed parser, and the paper artefacts were re-synced.
- (d3) "Best same-backbone baseline" is qualified (B0, B1-c, B2-7B only).
- (d4) The Open Images gap is now stated against B1, the better in-context baseline.
- (d5) The strong-prompt gap now uses the best strengthened baseline, and the B1 conflict gain (25.8 → 49.2) is reported.
- (d6) OWLv2 numbers are unified with Table 1.
- (d7) The o2 neutral-renaming rise for the 7B compiler is stated.
- (d8) The omission claims are qualified (stress set: 1 addition).
- (d9) The 7B Boolean row is described as a format failure.
- (d10) The compiler's nested-family win is stated.
- (d11) Abstract: coverage added. (d16) Abstract: wrong→right flips added.
- (d12) The abstainer is reported as better at ρ = 0.05.
- (d14) TOST margin and two-way analysis are labelled post hoc.
- (d15) The Boolean normaliser and the CoT budget re-run are disclosed in §6.
- (d17) Noise-table caption corrected.
- (d18) "nine" removed.
- (d19) "remove" → "greatly reduce".
- (d20) A Table 1 caption note points to the category-level analysis.
- (d21) "five seeds" explained as shared-lens checkpoints.
- (c3) LVIS: the in-context deficit is attributed to the adversarial name-conflict family; B1's WordNet-recall win is stated; "verify"/"fused" are defined.
- (c6) VL-32B rules-in-context conflict accuracy (90.6 vs 93.75, n = 32) is reported; Finding (ii) is revised.
- (c7) Prop. 8(C) is corrected: exact for 0/1 probabilities; min/max scoring is not a thresholded Boolean evaluation in general; the Kleene rule is stated as different.
- (c8) Cost units: provenance and comparability caveats added (prefill measurement, VL-32B prefill excluded, direct-CoT lower bound). The units were not re-measured, because no GPU was free.
- (c9) §8.3 now states that the GROUND T-Box component is inert on POPE.

**Not fixed** (needs resources or a larger change):
- user-authored ontologies (human study);
- a benchmark that is more sensitive to compilation errors;
- larger stress sets;
- VL-32B on Open Images and the re-generation of the 32B direct-CoT truncated outputs (GPUs 8/9 occupied by another user's jobs);
- an 8-page version (the author instructed no page limit and no appendix);
- re-measuring the cost units.
