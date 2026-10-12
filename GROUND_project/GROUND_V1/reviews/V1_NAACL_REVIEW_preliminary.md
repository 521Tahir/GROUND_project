# Preliminary independent review (Agent H, draft of 2026-10-12 10:15; TBD runs pending)

## Preliminary NAACL review: "Answering Under User Ontologies: Compile-then-Verify Grounding for Multimodal Language Models"

I read FINAL_GROUND_V1.pdf (25 pages) and all of `paper/sections/*.tex`, `tables/*.tex` and `tables/reused/*`. I checked the numbers against `results/TABLE_DATA/*.json` and spot-checked the code (`v1_difficult_cases.py`, `v1_aggregation.py`, and the vNext `oc_baselines.py` prompts). No files were modified.

### Summary of the submission

The paper defines "ontology-conditioned grounding". A user defines categories as unions of COCO/LVIS classes, optionally with add/remove edits, and the correct answer is whether any compiled leaf class is present in the image. It separates three error notions: ontology error, prior-consistent error, and name-attributable change measured by counterfactual renaming.

The method, GROUND-ONTO, has three steps:
- **Compile:** symbolic closure of a set expression, with validity checks.
- **Evidence:** per-leaf existence evidence computed once per image. This combines the Qwen2.5-VL-7B yes/no margin, a GROUND region-lens term and an OWLv2 detector score, calibrated on 12k DEV (image, leaf) labels.
- **Decision:** a max over compiled leaves, with UNKNOWN when coverage is missing.

The benchmark, OntoControl, has five parts: two generated ontologies (o1, o2) with renamed variants, WordNet with edits, an Open Images (OI) hierarchy restricted to COCO, and an LVIS split.

Main results:
- In-context baselines (B1 rules, B1-c member list) lose by 7–14 points and collapse under misleading names.
- A 32B chain-of-thought LLM compiler using the same evidence (B2-32B-CoT) is statistically tied on o1, o2 and OI. It trails by 0.35 points on WordNet and 0.55 on o1-misleading.
- The paper therefore re-frames its contribution as verified properties rather than accuracy.
- A separate trained "GROUND MLLM" is also reported on POPE, CHAIR and other benchmarks.

The draft is unusually candid about its limits. The disclosure of the parser fix, the "what the evidence does not support" paragraph and the reported losses are all to its credit. However, once you remove the in-context strawmen, the remaining scientific contribution is thin, and several headline claims are overstated relative to the data.

---

### Scores (1–5)

| Criterion | Score | One-line reason |
|---|---|---|
| Originality | 2 | Per-leaf decomposition plus max is CHiLS / VisProg / POPE-style querying. The "DL compiler" is set union and difference over 80 labels. The renaming intervention is the most original piece. |
| Technical soundness | 2.5 | Propositions are trivial or by construction. Prop. 1 is incorrect as stated under DL entailment when remove-edits are present (see c1). Some mechanistic claims are confounded. |
| Methodological rigor | 3 | Clean DEV/TEST discipline, clustered bootstrap, Holm correction, disclosed harness change. But TEST has been seen across versions, and the benchmark, baselines and parser changed after results were seen. |
| Experimental design | 2.5 | The benchmark is constructed so the gold answer is exactly the method's internal representation. Weak in-context prompts. One name draw per renaming condition. The key stronger baselines are TBD. |
| Statistical reliability | 3 | Good paired tests, but "tied" is argued from non-significance with roughly 10 discordant pairs. Category-level clustering is ignored. ECE is uninformative. |
| Reproducibility | 4 | Scripts regenerate the numbers from saved outputs, plus a changelog and manifests. Reused assets have unclear provenance with respect to the parser fix. |
| Significance | 2 | The accuracy advantage over a strong compiler is 0–0.5 points. Most claimed "properties" are shared by the B2 baseline (see a2). The fragment is very restrictive. |
| Clarity | 2 | 22 pages of main body against an 8-page limit. Half the floats belong to another paper. Internal jargon leaks into tables and figures. |
| Reviewer excitement | 2 | |
| Overall (ARR) | 2 (resubmit next cycle) | As submitted it would be desk-rejected for length. Even trimmed, the core claim is weak. |

My confidence is 4 out of 5.

---

### (a) Critical acceptance concerns, ranked

**1. Format: the paper is about 2.7× over the page limit.** The main body runs to page 22; Limitations is on p.22 and references on pp.23–25. NAACL long papers allow 8 pages. CHANGELOG_V1.md says "No appendix; all material is in the main paper." This is a desk-reject issue regardless of content.

**2. Once the strong baseline is included, the remaining claimed advantages mostly belong to the verify stage, not to symbolic compilation.**
- The B2 rows use "exactly GROUND-ONTO's evidence, aggregation and threshold procedure" (§6). B2-32B-CoT therefore inherits most of what Intro (iv) and §12 present as compilation's added value:
  - **Witness leaves and auditability:** any compiled list plus a max yields a witness leaf.
  - **UNKNOWN under missing coverage:** the decision rule is shared.
  - **No large model at query time:** B2 uses the 32B model only at compile time and queries the same 7B evidence model.
  - **Per-question cost that falls with each additional ontology:** in `cost_model.json`, the B2-32B-CoT curves also fall with O (for example 16.4 → 2.63 s/q from O=1 to O=10 at the first load).
- The PDF abstract says these are "properties a prompted compiler lacks," and Intro (iv) says "A prompted compiler provides none of these by construction." Both statements are false for at least four of the six listed properties.
- What remains specific to symbolic compilation is:
  - exact name invariance, which is by construction and which the paper itself says is "not an empirical finding";
  - rejection of out-of-fragment input, tested only on five toy cases (S6, Table 17);
  - 0.2–0.55 points of accuracy on two of six splits.
- The cost advantage over the only accuracy-matched competitor is small. In Table 22 it is 4,527 vs 4,932 GPU-s in scenario (1), about 8%, and 15,091 vs 16,052 in the edit scenario (4), about 6%. It is large only in scenario (5), a single question.

**3. The main gap against in-context baselines is a query-decomposition effect, not "lexical knowledge interference."** The paper's framing (Conclusion: "interfaces that give the model the ontology as text let the model's lexical knowledge interfere") is not what the bulk of the data shows.
- Prior-conflict questions are only 132/3271 (4%) of o1 and 217/3106 (7%) of o2.
- On nonce depth-1 categories (family F1), which have no lexical prior, B1-c gets 89.5% vs 96.8% for ONTO V1 (`main_results.json`, by_family F1).
- Plain-Qwen evidence over compiled leaves, with no detector, lens or calibration, gets 94.9% vs 87.3% for B1-c on o1.
- So most of the gap is "k atomic existence queries beat one disjunctive question." That is expected and is what CHiLS-, VisProg- and POPE-style querying already exploit.
- B1-c is also 3× cheaper (0.39 vs 1.20 GPU s/q in Table 5) because it makes one forward pass instead of k. The comparison is not compute-matched, despite the §7.4 heading.

**4. The benchmark is constructed so that gold equals the method's internal representation.** Gold (Eq. 1) is a Boolean OR over COCO/LVIS class labels of the compiled set. GROUND-ONTO asks "Is there a c?" for exactly those classes, fits its calibrator on 12k DEV labels of exactly those classes, and adds a COCO-class detector.
- The task reduces to multi-label COCO classification plus set algebra.
- The "controlled ontologies" are random unions with random "foreign" additions. Fig. 10 shows "food" redefined to include clock and horse. That is far from the motivating examples in §1 (e-scooters as vehicles, cutting boards as kitchenware), and neither of those objects is even in the 80-class COCO vocabulary.
- There is no naturalistic user ontology (§13 admits this), and the fragment excludes attributes, relations and conjunctions. Real-world significance is therefore weak.

**5. The misleading-name result is confounded by the direction of the name prior and by the prompt.**
- Misleading names are LVIS objects that are not COCO classes, so they are almost always absent from COCO images. B0 under o1-misleading has FNR 79.2% and FPR 5.5% (`main_results.json`).
- Of B1-c's 961 flips, 825 are yes→no (`name_intervention.json`, o1/misleading).
- "96%/91% of errors agree with the model's no-definition answer" is therefore close to tautological: it mostly says the errors are false negatives. It does not show a general "pull toward the name's prior." A bidirectional test needs misleading names of present or common objects.
- The B1-c prompt in `oc_baselines.py` is 'In this task, a "<Q>" means any of: <members>.' followed by 'Is there a "<Q>" in the image? Answer yes or no.' The model is literally asked whether a "flamingo" is in the image, with no instruction to override the ordinary meaning or to check each member. The collapse may be partly a prompt artefact. Stronger in-context prompts are not reported; Direct CoT, which might address this, is TBD.

**6. "Neutral renaming as control" is a single draw and is not neutral.**
- Neutral renaming shifts error by −5.40 points (B2-32B, o1), +5.67 (B2-7B, o2) and +4.01 (B1-c, o1) (Table 15).
- With one name assignment per condition, the "misleading minus neutral" difference has no estimate of between-draw variance.
- The image-clustered CI treats roughly 2,400 questions as the units, but the manipulation is applied to only about 22 nonce categories.
- Several draws per condition are needed, with category-level (or two-way image × category) resampling.

**7. Soundness of Proposition 1, which is the formal centrepiece.**
- Definition 1 interprets remove-edits as Q ≡ ((⊔Cᵢ) ⊓ ¬⊔R) ⊔ ⊔A. It also states that "F contains no axioms relating two leaves," so there are no disjointness axioms between leaves.
- Under standard (open-world) DL semantics, T ⊭ c ⊑ ¬r for distinct atomic leaves c and r, because some model can put an element in both. So for any Q with R ≠ ∅, the entailed set {c : T ⊨ c ⊑ Q} does **not** contain the members of L∖R, contrary to Prop. 1.
- The proof's "edits restrict the extension over V by set difference" quietly switches to closed-world, set-over-labels semantics.
- Fix: add pairwise disjointness (or UNA plus a partition) over V, or drop the "T ⊨" entailment framing and define compilation as set algebra.
- Smaller issues:
  - The proof cites "line 7," but the update is on lines 10–11 of the rendered Algorithm 1.
  - Prop. 4 has no proof, although §1 claims "seven propositions and their proofs."
  - Props. 2, 3, 5 and 6 are one-line facts (short-circuit OR, Boole/Fréchet bounds). Presenting them as a contribution invites a negative reaction from a theory-aware reviewer.

**8. Many conclusions depend on TBD runs, and the paper is incomplete without them.** Contribution 4 (the compute-matched comparison with direct multimodal CoT and VL-32B) is entirely TBD: Table 5 rows, §7.4 text, the §10 CoT cost units, the Direct-CoT rows of Table 15, and all of Table 16 except the ONTO row, which is by construction. Claims that depend on these:
- Intro (ii): "this, not model scale, is the decisive ingredient." Without VL-32B in-context and Direct CoT this is untested for in-context interfaces.
- Discussion: "in-context answering with a strong model is cheaper" for a single ontology. Only 7B B1-c cost is measured.
- §9.2 rule-wording conclusions and the Discussion's "surface rewording alone moves answers." There is currently no measured rewording result for any baseline, so this sentence in §12 is unsupported.
- Intro contribution 3: "We report measured cost for every row." This is not true even setting aside the TBDs; Table 1 rows carry no cost.

---

### (b) Fixes that would most raise my score

1. **Cut to 8 pages.** Move the GROUND MLLM material (§8.3, Tables 8–14, Figs. 3, 4 and 9, Table 23) out entirely; it is a different paper. Move Tables 17–21 and 24 to an appendix.
2. **Re-centre the contribution honestly.** State it as "decomposition into per-leaf verification is what fixes in-context failure; symbolic vs strong-LLM compilation matters for invariance and validation, not accuracy." Then drop the claims that B2 lacks UNKNOWN, witnesses, amortisation or query-time model size, or demonstrate them explicitly by running B2 under the same three-valued rule.
3. **Measure the properties that actually distinguish compilation, against B2.** Examples:
   - adversarial and invalid ontologies (cycles, contradictory edits, out-of-vocabulary members, unsupported operators), measuring how often B2-32B-CoT silently produces a plausible but wrong list;
   - deeper nesting and larger ontologies, where LLM omissions should grow;
   - edits sequences, measuring list drift across versions.
   This is where the claimed value lies, and it is currently untested for baselines.
4. **Stronger in-context baselines:**
   - instruction-strengthened prompts ("use only the definition; ignore the usual meaning"; "list which members are visible, then answer");
   - a self-decomposing MLLM agent (ViperGPT-style);
   - frontier API MLLMs (GPT-4o or Gemini) in context.
   Without these, "in-context use is unreliable" is a statement about a 7B model with a minimal prompt.
5. **Fix the renaming design.** Use 5–10 independent draws for each of neutral, misleading-absent and misleading-present names (names of objects frequent in COCO, giving a "yes" prior). Report the distribution of Δerr across draws and resample over categories. Report prior-consistency separately for errors on gold-yes and gold-no questions.
6. **Fix Prop. 1** with disjointness or UNA axioms over V, or with explicit closed-world semantics. Demote the trivial propositions to remarks.
7. **Statistics.**
   - Replace "statistically tied" with an equivalence test (TOST with a stated margin) or with "the difference is at most X points with 95% confidence."
   - Use two-way (image × category) cluster bootstrap. The B2-CoT gap comes from 4 mis-compiled categories out of 29, so categories are the relevant unit.
   - Report the number of discordant pairs in the text alongside the p-values.
8. **Naturalistic and external data.**
   - Real user-style taxonomies with realistic edits (retail, safety policy, annotation-guideline remaps).
   - Open Images *images* with the Open Images hierarchy (about 600 classes), rather than the hierarchy restricted to COCO images. This also addresses COCO pre-training contamination, which plausibly helps per-leaf POPE-style queries more than disjunctive in-context queries; §13's "affects all methods equally" is unsupported.
   - Report UNKNOWN in a realistic partial-vocabulary setting rather than only under synthetic random leaf drops.
9. **Abstention evaluation.** Compare the three-valued rule with a confidence-based abstainer at matched coverage. The abstract's "0.1% vs 14.7%" compares an abstainer answering 39.2% of questions with a non-abstainer answering 100%.
10. **Calibration metric.** Report class-conditional ECE or ECE on positives, or a reliability diagram. ECE pooled over all 80 leaves (`leaf_ece` in `v1_aggregation.py`) is dominated by easy negatives, so 0.0043 is uninformative.
11. **Report direct-CoT parse-failure rates**, and the leaf count used in each cost figure.

---

### (c) Factual errors, inconsistencies and overclaims (checked against JSON and code)

1. **The PDF is stale relative to the source.** The PDF abstract ("With oracle-retrieved rules the backbone reaches 81.9% … trails only on WordNet (+0.35 points) and under misleading names (+0.55) …") differs from the current `00_abstract.tex`, which was edited at 10:18 after the 10:15 PDF build. Rebuild before circulating.
2. **Abstract (PDF): "trails … under misleading names (+0.55)."** This holds only for o1-misleading. On o2-misleading, B2-32B-CoT+V1 is exactly tied (Δ = 0.00, CI [−0.19, +0.19], McNemar p = 1; Table 3, `main_results.json`). It should say "on o1 with misleading names," as §7.2 does.
3. **Abstract and Intro (iv): the cost and UNKNOWN properties attributed only to compilation.** Contradicted by `cost_model.json`, where B2 curves also decrease with O, and by the shared decision rule (§6, Fairness). See (a)2.
4. **§12 (6) "No large model at query time" as a differentiator.** B2-32B-CoT also uses only the 7B evidence model at query time.
5. **§7.2 vs Table 3 report different p-values for the same comparison without explanation.** The text gives o1 "Holm p = 0.0858" and WordNet p = 0.0088 (bootstrap with Holm, `main_results.json`). Table 3 gives McNemar p = 0.109 and 0.0127 (`paired_vs_compiler.json`). State which test underlies "tied."
6. **o1 "tied" sits on a CI with lower bound exactly +0.00** ([0.00, 0.37]), from 8 vs 2 discordant pairs. ONTO is numerically ahead on every non-identical split. Say so rather than "tied."
7. **Table 5 cost vs §10.**
   - In Table 5, the GPU s/q for B2-32B-CoT (1.20) is identical to GROUND-ONTO V1 (1.20). `compute_matched.json` has `compile_s_per_category: None`, so compile cost is excluded. Yet §10 and the Fig. 8 caption say B2 "pays 11.33 s per category … plus loading."
   - Table 5 uses 66 leaves per image (`cost_note`: "13.13 s/image (66 leaves + OWLv2)"), while §10 and Table 22 assume all 80 leaves are scored (15.09 s/image).
   - Neither discrepancy is stated in a caption.
8. **§8.1 sequential savings are measured for A1, not the deployed A4.** "Sequential evaluation visits 5.51 instead of 8.36 leaves (34% fewer)" is computed with A1 (`aggregation.json`: "Adaptive verification (A1 …)"; Table 7 row "Sequential (A1)"). The abstract attributes the 34% saving to the V1 interface, whose deployed rule is A4.
9. **§9.3 "Incorrect evidence … replaced adversarially."** In `v1_difficult_cases.py` (E3), (image, leaf) pairs are chosen at random with probability ε and given a random score from the opposite class. That is random label noise, not an adversarial attack. Also, only the MLLM score is corrupted while OWLv2 stays clean, so "the detector source cushions the loss" holds by construction.
10. **§8.1 "Calibration is good at the leaf level (TEST ECE 0.0043)."** This is ECE over all (image, leaf) pairs, dominated by negatives. It is not evidence of good calibration on positives.
11. **§7.1: B1-c "does not help on prior-conflict questions."** On o2 it is *worse* than B1 (19.4 vs 32.3, Table 2). The text should say "does not help, and on o2 hurts."
12. **Table 2 is not discussed.** On o1 conflicts, ONTO V1 (92.4) is below ONTO A0 (93.2), B2-32B-CoT+A0 (93.9) and B2-32B-CoT+V1 (93.2). The V1 calibration slightly hurts conflict accuracy on o1. The n = 132 conflict cell needs a CI.
13. **§10 "Per token, GROUND decodes faster than VCD and OPERA, but its prefill is slower."** Table 23 shows prefill of 500.9 ms (short answers) or 388.6 ms (captions), against 858.5 ms for OPERA. GROUND's prefill is faster than OPERA's in both modes and faster than VCD's (469.7) for captions.
14. **§8.3 "On the strict caption ontology-consistency metric it is best."** True for OCR-in strict (70.2 vs 66.0). But Table 10 also shows OCR-in legacy, where the post-hoc DL verifier scores 92.6 against GROUND's 46.4. That metric is not mentioned in the text. Either remove the legacy columns or discuss them.
15. **§11: "They show prior-conflict cases that every in-context baseline gets wrong."** Fig. 10 shows only "B2 LLM-compiled" (apparently the weak compiler), not any in-context baseline. Picking the weakest B2 for qualitative contrast is also selective; show B2-32B-CoT.
16. **§11: "The curve is not monotone at low coverage."** This understates Fig. 11. For o2, risk at about 40% coverage (≈6.8%) is almost as high as at full coverage (≈7.1%).
17. **§12: "surface rewording alone moves answers."** No baseline rewording result exists yet (Table 16 is all TBD). Remove this until the runs land.
18. **§12: "This holds across three MLLM backbones, a detector, … and an 866-leaf vocabulary."** Other backbones are evaluated only on o1/o2 with A0-style evidence (Fig. 2), and LVIS uses the A0 rule, not V1 (Table 4 caption). The V1 claims are shown only for Qwen.
19. **§6 "TEST is scored once."** This conflicts with §13 "Post-hoc findings": the 32B and CoT baselines, the misleading variant and the parser fix were all introduced after TEST results were seen, and a previous draft reported TEST. Reword to "the final protocol scores TEST once; earlier versions saw TEST."
20. **§5: "A first misleading variant … was discarded and replaced."** This is a benchmark change made after results were seen. It is disclosed, but the discarded variant's results should be reported, with an assessment of whether the replacement changed conclusions.
21. **§6: "pre-registered" 800-question subsets.** No public registration is cited. Use "fixed in advance (seed string …)."
22. **"KG/Ontology-RAG" label for B1.** B1 is oracle-retrieved rules in the prompt, not an implementation of OG-RAG (Sharma et al. 2025). The label overstates baseline coverage.
23. **Table 4 (LVIS).**
    - It has two GROUND-ONTO rows, "(verify)" 94.4±0.4 and "(fused)" 94.5±0.0, neither defined in the text.
    - The text uses the fused row ("94.5% … within 0.3 points") and quotes conflict-no 95.3% for ONTO. That is the fused row; "verify" gets 97.4.
    - The B1-c baseline is labelled "B1 compiled member list."
    - B0's degenerate DEV threshold (49.9% accuracy, WordNet recall 0.0) is admitted, but it makes that row uninformative.
24. **Provenance of reused assets.** `acl_numbers.tex`, Table 4, Table 21, Fig. 2 ("B2 reuses the Qwen-compiled lists"), Fig. 7 and Fig. 10 come from `experiments/ground_vnext_20261010T021748Z`. They were regenerated at 09:59 on 2026-10-12, after the parser-fix snapshot at 09:55, but `_superseded_parser_v1/` contains no LVIS compile files. The paper says "Every number … uses the fixed parser." Confirm this for LVIS and for the cross-backbone B2 numbers, or qualify the sentence.
25. **§1 "seven propositions and their proofs."** Prop. 4 has no proof.
26. **Table 6 / §7.4: "differ by 95.74 vs 95.65."** Fine, but Table 1 reports checkpoint gx23_s0, which is the tied-best seed for ONTO V1 on o1 (95.93; the five seeds range from 95.48 to 95.93). The 5-seed mean gap (0.10) is smaller than the headline gap (0.18). Report the mean as the headline, or justify s0.
27. **§13 "affects all methods that share a backbone equally"** (COCO pre-training overlap). This is unsupported. Memorised COCO object presence plausibly helps atomic "Is there a c?" queries more than definition-conditioned queries.

Items I checked and found consistent with the JSON:
- Table 1 values and daggers (Holm p from `main_results.json`).
- Table 3 cells.
- Table 15 values; 852 correct→wrong vs 167; prior-consistent shares of 96%, 91%, 54% and 55%.
- Leakage claims (largest move 0.57, on o2; same direction within each benchmark; one ordering flip, A1 vs A4 on o2, within 0.1).
- §9.3 coverage and union numbers.
- The break-even values 3, 11 and 33.
- Seeds table values.

---

### (d) Presentation problems

- **Length and structure:** 22 pages of main text. §8.3 plus Tables 8–14 and Figs. 3–4 (the GROUND MLLM) are an unrelated paper in the middle of the ablations. Tables 11–14 and Figs. 3–4 are never referenced in the text (`tab:gablation`, `tab:domain`, `tab:muslr`, `tab:gpaired`, `fig:gap`, `fig:gabl` are defined but not cited). Table 9 introduces "GROUND-TL (task LoRA)" without definition.
- **Internal jargon leaking into the paper:** "gx23_s0" (§6), "GROUND v4.2.7" (Fig. 3), "legacy runtime v4.2.5" (Fig. 4), "config A / config B" (Fig. 9), "Protocol B" (Tables 8–9), "(W6)" in the §9.3 title (a reviewer-response label), and "earlier runtime (earlier runtime)" duplicated in Table 11. Table 11 also has an encoding bug, "etaŒ1".
- **Self-references to earlier drafts in the body** ("A previous version of this work called…", §1; "Our previous draft framed the result as an accuracy win…", §12). These belong in a resubmission note, not the anonymous paper, and they risk de-anonymisation.
- **Fig. 10:** the per-panel text is unreadably small at print size, and the panels compare only against B2 (see c15).
- **Fig. 6c:** the x-axis label "union size k (random leaf sets" is truncated, and log₂ ticks are rendered as 2¹, 2³, 2⁵ without explanation.
- **Table 1** mixes three evidence variants and four compilers in one block. Splitting it into in-context, compile-with-same-evidence, and ablations would make the main comparison (ONTO V1 vs B2-32B-CoT V1) readable at a glance. The "o1-mis./o2-mis." columns repeat identical values for name-blind rows, which wastes space.
- **Tables 8–10 and 12–13** show ±0.0 SDs over "5 seeds" (for example MMMU 52.7±0.0, medical 56.1±0.0). That signals deterministic reruns, not seeds; say so or drop the SDs.
- **Notation drift:** GROUND-ONTO, GROUND-ONTO_V1, "V1 (A4)", "two-source calibrated", "V1 evidence" and "A4 evidence" all name the same thing. B1-c appears as "B1 compiled member list" in Table 4 and "B1-compiled" in Table 21.
- **TBD-heavy floats** (Tables 5 and 16, and parts of Table 15) should not appear in a review copy. If the runs do not finish, remove them and the dependent claims.

**Bottom line:** the work is honest and carefully instrumented. But the result that survives the strong baseline (a 0–0.5-point accuracy edge and by-construction name invariance over a union-only fragment on COCO labels) is too small and too self-defined for a NAACL main-conference paper. Format alone would cause a desk reject. The most promising path is to make the paper about measured compilation-specific properties against strong LLM compilers (fixes 3, 5 and 8), on naturalistic ontologies and non-COCO images, in 8 pages.
