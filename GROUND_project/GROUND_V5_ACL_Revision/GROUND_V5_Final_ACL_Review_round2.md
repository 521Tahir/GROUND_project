# Second-Round ACL Review: "GROUND-ONTO: Verifiable Visual Reasoning under User-Defined Ontologies" (conference version)

Reviewed artefact: `/home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/paper_short/main.pdf` (34 pages: body pp. 1–8, Limitations pp. 9–10, Ethics p. 11, references pp. 11–15, Appendices A–G pp. 15–34). Supplement consulted only to check claims: `/home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/paper/main.pdf` (88 pages). Where a claim could not be settled from the two PDFs I checked the released result files and locked scripts named in Appendix C (the paper invites this: "every result file is listed with a content hash"). Date: 2026-10-26. Same reviewer as round 1 (`GROUND_V5_Final_ACL_Review.md`, overall 3/5). Page numbers refer to the conference PDF unless marked "long".

---

## 1. What changed, and whether each round-1 blocker is addressed

### 1.1 The authors' five claimed changes, verified against the PDF

| Claim | Verified? | Evidence |
|---|---|---|
| (a) An 8-page body exists and keeps every negative result | **Yes.** | The Conclusion ends on p. 8 (line 688); Limitations start on p. 9. Section 6 "What Did Not Improve" (p. 8) and the abstract (p. 1, lines 37–45) list: HV5-4 fails; WMC beat the V3 band; most V5 gain is evidence not rule; selection does not find the best member on 8 of 11 inspected sets; translators tie where their formulas are exact; the learned rule is not beaten; thresholds remain far below one half; the bound is loose; the detector prior does not help the proof-guided order; equal-caching cost reversal; hardest subsets stay hard. Nothing from round 1's list is missing. |
| (b) A split-development certified tier (calibrator on half A, conformal thresholds on half B) resolves the exchangeability caveat | **Partly.** | Appendix F and Table 30 (pp. 31, 33): 95/105-image halves by image-id hash, member re-selected, TEST scored once; PartialMix-V5 97.6 % / 64.2 % certified at 98.8 %; Bool-V5 94.4 % / 86.7 % at 96.3 %. Numbers match `v5_split_certified.json`. The assumption of Theorem 3 now holds for the split tier. But (i) it is post-hoc, and the confirmatory tables, Section 5.2 and the abstract's "64.5 % and 90.2 % of its answers certified" (p. 1) still report the in-sample tier; (ii) the split tier's mean nominal bound on Bool-V5 is **0.77** (Table 30), i.e. a risk bound of 77 %, which is not "loose", it is vacuous; the deployed tier's Bool-V5 bound is never stated (the result file records it as `null`). |
| (c) A learned decision rule over the same leaf probabilities (logistic regression, MLP) as a control | **Yes, with a caveat on what it tests.** | Section 5.3 (p. 8), Appendix F, Table 31 (p. 34); matches `v5_learned_rule_v5.json` / `_v3.json`. The 32 features are "the lower and upper value under every aggregation candidate of the family, the deployed band's answer, and formula statistics" (p. 31). This is a stacking model over the family's own outputs, so "indistinguishable from the family" is close to tautological; it tests whether a learned combination of members beats a selected member, not whether a rule learned from leaf probabilities without the family would. It is still a fair answer to my round-1 request, which asked for a rule "on the leaf-probability vector of the formula"; the authors chose a fixed-length encoding that happens to be the family. |
| (d) An operating-point transfer matrix across benchmarks | **Yes, within one task and one generator.** | Table 32 (p. 34) matches `v5_transfer.json`: 0.17 / 0.40 points between the three-state sets; −1.0 to 0.91 among the four forced sets. But the target's own calibrator is kept ("with that benchmark's own calibrated probabilities", p. 33), so only the member and thresholds transfer, not the component the paper itself credits with most of the V5 gain; and in 6 of the 14 transfers the source and target had selected the same member, so those cells test thresholds only. |
| (e) Caption / cross-reference / figure-size items fixed | **Partly.** | Table 20's phantom "Bool-V3 row" caption is gone (now Table 19, p. 27); "first configuration" is disambiguated by footnote 1 (p. 1) and Appendix C; the §6.2/§6.3 cross-references now point to Section 4; HV5-4's "p = 1 by protocol" is explained (Table 18 caption, p. 27); the abstract's "46.2–53.2 %" now excludes the forced variant (I4 fixed). **Not fixed:** Figure 1 was moved to Appendix B at the same size (text 4.3–5.2 pt, p. 19); the registry placeholder remains (p. 21); "0.010 ms per question" remains unexplained (p. 18); the W1 p95 of 11.25 s remains unexplained (Table 21, p. 28); Table 18 is still not in hypothesis order (p. 27). **New:** Table 1 (p. 6) is set at 4.3–5.4 pt and Tables 2–4 (pp. 6–7) at 6.7–7.0 pt in the body; Tables 10–13 (p. 25) at 3.3–5.0 pt; Tables 14–16 (p. 26) at 5.8 pt. |

### 1.2 Round-1 blockers

| Round-1 item | Status | Note |
|---|---|---|
| L1 Not an ACL-length paper (43-page body) | **Addressed.** | Body ends on p. 8; appendices carry the rest. The 8-page story leads with the semantics, Stage A, the perception-fixed control, then Stage B, then the negatives. This is the paper I asked for. |
| U2 / Weakness 2: conformal guarantee applied on in-sample scores | **Partly addressed.** | The split-fit tier exists, is honestly labelled post-hoc, and the Limitations and Appendix A.7 keep the caveat on the deployed tier. The confirmatory numbers and the abstract still come from the in-sample tier. The bound is now shown to be vacuous on the Boolean task (0.77). |
| Weakness 3: V5 additions do not demonstrably improve on V3 | **Addressed by framing.** | Section 6 says so in the first paragraph; the abstract says so. The 8-page version no longer sells the family as an accuracy mechanism. |
| Weakness 4: gold is the authors' semantics; no human validation | **Not addressed.** | Limitations (p. 9): "We have no human three-state gold labels". No new data. |
| Weakness 5: narrow scope, missing natural baselines | **Partly addressed.** | Learned rule added; transfer added. Still Qwen-only, 80 COCO classes, one real taxonomy, no off-the-shelf neuro-symbolic system. |
| §5 step 2 (split tier) | Done (post-hoc). | |
| §5 step 3 (learned rule) | Done (post-hoc). | |
| §5 step 4 (transfer) | Done (post-hoc). | |
| §5 step 5 (human-authored ontology or human labels) | Not done. | |
| §5 step 6 (minor fixes) | Partly done; see 1.1(e). | |
| I1–I7, U1–U6, C1–C5 | I1, I2, I3, I4, I6(no), I7(partly: V5 caveat now in Limitations and A.7, not in Theorem 1/Algorithm 1), U1 (Stage B detector claim removed; Stage A Table 12 cited instead), C1 (fixed: "72 concepts"), C3 (fixed), C4 (fixed) addressed. U3, U5, U6, I6 remain; U4 is moot in the short version. | |

### 1.3 A new finding that the authors must correct: the member-selection rule described is not the one applied on the confirmatory benchmarks

This is visible in the conference PDF itself. Section 3 (p. 4) and Appendix C (p. 22) state the rule: "every member's operating point is fit on four folds and scored on the held-out fold; the member with the best pooled held-out accuracy is deployed, ties within a tenth of a point going to the earliest member in the order hybrid-product, hybrid-Gödel, hybrid-Frank, product, Gödel, two-level, Frank, crisp, band". Section 5.2 (p. 7) then asserts "On both development splits the deployed member tops the held-out ranking (Table 17)".

Table 17 (p. 26) contradicts this. On PartialMix-V5 the deployed hybrid-product has pooled held-out accuracy 97.67 while product, frank:10, frank:100, frank:3 and twolevel have 97.83, a gap of 0.16 points, outside the stated 0.1-point tolerance; under the stated rule the deployed member would be **product**. On Bool-V5 the deployed frank:10 (93.23) is top, but Gödel (93.15) is within the 0.1-point tolerance and earlier in the stated order; under the stated rule the deployed member would be **Gödel**.

I checked the locked artefact to see which rule actually ran. The pre-registered protocol (`GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md`, line 35) and the locked config (`v5_rule_config.json`, `"selection": "cv"`, `"select_tolerance_pts": 0.1`) say cross-validation. The family module's `_cv_select` implements it correctly. But the locked analysis script `GROUND_V5/code/v5_confirmatory.py` (hash matches the lock) discards the returned order and re-sorts by full-development accuracy with exact ties:

```
CAND, order, LOWS, GRID = FAMPM.select_three(qd, DEV)
...
order = sorted(CAND, key=lambda n: (-round(CAND[n][0], 12), family_rank(n), n)); SEL_PM = order[0]
```

and likewise `orderb = sorted(BC, ...)` for Bool-V5. Re-running both rules on the numbers recorded in `v5_confirmatory.json` reproduces the recorded deployment order exactly under "full-DEV accuracy, zero tolerance" on both benchmarks, and under the described CV rule on neither (it would give product and Gödel). The post-hoc runs (`v5_posthoc_prior.py`) and the split tier (`v5_split_certified.py`) use `order[0]` from the CV selector, so they *did* follow the described rule. The paper therefore reports members selected by two different rules without saying so, and attributes the split tier's member change (hybrid-product to frank:10) to the half-A probabilities when part of it is the different rule.

Numerical consequence: none that changes a conclusion. On PartialMix-V5 product reaches the same 97.8 % (Table 3, difference 0.00 [−0.45, 0.44]); on Bool-V5 Gödel reaches 94.2 % (Table 4, +0.22 [−0.26, 0.73]); HV5-1, HV5-3 and the non-inferiority tests would hold with either member, and every member is reported. But for a paper whose distinguishing virtue is "pre-registered, analysis run once", a description of the selection procedure that does not match the procedure executed, together with a false sentence ("tops the held-out ranking"), is an inaccurate-reporting item of the same kind as the conformal one I raised in round 1, and it must be corrected and logged as a deviation from the protocol. It is a bug in a locked script, not a selection on TEST; I say so explicitly so that it is not over-read.

Two related provenance errors: (i) the paper cites the Stage B lock as "commit 3d4bd46" (pp. 5, 21). That commit (2026-10-14) is the V4 pre-registration lock; the V5 lock is `6a379c0` / main head `78bf716`, 2026-10-20T02:47Z, as `PREREGISTRATION_HASHES_V5.json` and the archived stdout record. (ii) Appendix C says "No change was made to any Stage B benchmark file, hypothesis or statistic after the lock" (p. 22). True as worded, but the hashed decision module `decide.py` was changed after the lock, after the PartialMix-V5 stage of the first attempt had printed, to fix non-termination on T11–T12 (the deviations log records it, with a value-identity check on 15,084 cases). This belongs in the paper's deviation list (i)–(iii), not only in the artefact.

---

## 2. Scores (ACL scale 1–5), compared with round 1

| Criterion | Round 1 | Round 2 | Reason for change |
|---|---|---|---|
| Novelty | 3 | **3** | Unchanged content; the paper still says "No ingredient is new (Section 2); we claim the combination" (p. 2). |
| Technical soundness | 3 | **3** | Conformal issue fixed post-hoc (+), but the selection rule described is not the one executed on the confirmatory sets (−), and the certified tier's bound is vacuous on the Boolean task (−). Net unchanged. |
| Mathematical rigor | 4 | **4** | Same proofs; Theorem 3's scope is now stated correctly in A.7 and Limitations. |
| Experimental validity | 3 | **3** | Two useful post-hoc controls added; gold still equals the system's semantics; 400-image sets; the deployed-member discrepancy and the wrong lock commit cost what the new controls gained. |
| Strength of baselines | 3 | **4** | The learned-rule control I asked for exists and is run properly (DEV-only, CV-selected regularisation, TEST once). Remaining gaps are model diversity, not within-paradigm coverage. |
| Scientific significance | 3 | **3** | The perception-held-fixed finding is now the centre of the 8-page story (p. 6), which is right; the V5 machinery is honestly reported as not buying accuracy. |
| Generalization | 2 | **3** | Transfer of operating points within a task is now measured (Table 32). The scope objections (80 classes, one taxonomy, Qwen only, templated concepts, same generator) remain and cap it here. |
| Clarity | 2 | **3** | The 8-page body is well organised and readable; but body tables at 4–7 pt, Figure 1 at 4–5 pt, and dense number-per-clause prose hold it below 4. |
| Reproducibility | 4 | **4** | All numbers I checked match the named result files; scripts named; but the cited lock commit is wrong, the registry URL is a placeholder, and the selection module (`family.py`) was not in the lock's hash list although the paper says "the decision module ... hashed". |
| **Overall** | **3** | **4 (weak accept), conditional** | All three round-1 blockers are addressed (length, conformal re-scoped, learned rule). What remains is (a) a description-of-procedure error whose correction changes no conclusion and (b) scope limits that are stated. I would hold at 3 if the authors do not correct 1.3 and the lock commit, because the paper's credibility rests on its protocol claims being literally true. |

### 2.1 Novelty 3/5
Unchanged. The authors' own position is the trigger (p. 2: "No ingredient is new"; p. 10: "the family is an evaluation of known aggregation semantics ... rather than a new rule"). What is new: definitional UNKNOWN as a derived, certified verdict over free names (Prop. 12, 18); closure-bound certificates validated on 11 taxonomy releases (Table 14); the end-to-end contract. A composition with one conceptual idea.

### 2.2 Technical soundness 3/5
Positive: the formal core is unchanged and property-tested (Table 5, 37 tests; audit 125 more). The split tier (Table 30) makes Theorem 3 applicable to one configuration, and the paper no longer claims the bound for the deployed tier without a caveat. Negative: (i) the selection rule as described is not the one executed (1.3); (ii) the certified tier's bound averages 0.77 on Bool-V5, i.e. "this answer is wrong with probability at most 77 %", and the deployed tier's Bool-V5 bound is not stated at all; (iii) malformed inputs still crash and V5 budget overruns still propagate as exceptions (p. 9, p. 10) — disclosed, unchanged. (iv) Minor: the split tier's member is re-selected by CV "on all development questions with the half-A probabilities" (p. 31), so the CV estimate still scores half-A images whose leaf labels fitted the calibrator; TEST is unaffected.

### 2.3 Mathematical rigor 4/5
Lemmas 5–6, Prop. 7–8, Theorem 1, Lemma 9–10, Prop. 11–12, Theorem 14, Prop. 15–18 are elementary and correct; A.7 now separates unconditional from conditional statements and names the deployed-tier caveat. Still: "0.010 ms per question on average" (p. 18) without saying whether the SAT stage alone or the whole evaluator is timed; "Proof of Theorem 1" appears twice (A.2 p. 16 for exactness, A.4 p. 17 for conformance) without saying which part each proves.

### 2.4 Experimental validity 3/5
Strengths as before (pre-registration, Holm, two-way bootstrap, second-program gold, all members reported). New strengths: Tables 30–32 are run once on TEST and labelled post-hoc everywhere. Weaknesses: (a) gold is the system's own semantics (p. 5: "its accuracy measures its perception ... that of other methods perception and interpretation together"); (b) 400 test images per round; (c) the confirmatory deployed members were not chosen by the stated rule (1.3); (d) the MLP row is mis-explained: the paper says it "overfits the 1,240 development questions" (p. 33), but its five-fold DEV accuracy in the result file is 92.9 % against 83.4 % on TEST, so cross-validation did not detect any overfitting; the drop is a DEV-to-TEST template shift (DEV templates T1–T3, TEST T4–T12), which is a different and more interesting finding (the learned rule does not transfer across templates; the family does); (e) HV5-2a/b and HV5-3b remain non-inferiority tests against own variants at a one-point margin.

### 2.5 Strength of baselines 4/5
Present: B0/B1/B1-c with four abstention schemes plus the status-aware hybrid, direct CoT, three translator sizes (controlled and independently tuned), reasoning-only 7B/32B/32B-CoT with the system's own leaf decisions, VL-32B in context, WMC, misleading names, every family member, and now logistic regression and an MLP over the same evidence, and transferred operating points. Missing: any non-Qwen or proprietary MLLM ("only Qwen-family models were available to us", p. 10); an off-the-shelf neuro-symbolic VQA system on these benchmarks; a learned rule whose features are not the family's own values.

### 2.6 Scientific significance 3/5
The 8-page version correctly centres the finding that language models given the system's own leaf decisions reach at most 71.9 % / 80.5 % where the symbolic evaluation reaches 94–95 % (p. 6, Table 9). The system itself remains a propositional fragment over 80 classes; the V5 additions are reported as not buying accuracy; the certified tier certifies with a vacuous bound on the Boolean task.

### 2.7 Generalization 3/5
Up one point for Table 32: a member and thresholds selected on one benchmark lose at most about one point on another of the same task, which answers my specific "no transfer tested" objection. Capped at 3 because: the target calibrator is re-fitted per benchmark; all benchmarks "draw their questions by the same procedure" (p. 33); one vocabulary, one real taxonomy, one model family, templated concepts; the title's "user-defined" ontologies are still generated or string-mapped by the authors.

### 2.8 Clarity 3/5
Up one point. The body is now a readable conference paper with a clear research-question structure, and the version vocabulary is confined to a footnote and Appendix C. Held at 3 by: Table 1 (p. 6) at 4.3–5.4 pt, Tables 2–4 (pp. 6–7) at 6.7–7.0 pt, Figure 1 (p. 19) at 4.3–5.2 pt, Tables 10–13 (p. 25) at 3.3–5.0 pt; calibrator names "A4"/"A5" (p. 3) used without definition in the body; sentences that pack five numbers and two cross-references ("the V3 band re-run on the V5 evidence gives 97.1 %, losing YES recall as before; three Frank-based members are marginally ahead within the interval (Section 6)", p. 6); the garbled parenthetical on p. 31 ("post-hoc (exploratory, post-hoc (after the confirmatory run); not pre-registered)").

### 2.9 Reproducibility 4/5
Every number I checked matches the named result files (`v5_split_certified.json`, `v5_learned_rule_v5.json`, `v5_learned_rule_v3.json`, `v5_transfer.json`, `v5_confirmatory.json`); prompts, grids, seeds, hashes, archived stdout. Deductions: wrong lock commit cited; registry placeholder (p. 21); `family.py` (selection) absent from the hash list; artefact not yet available to reviewers.

### 2.10 Overall 4/5 (weak accept), conditional on corrections
The authors did what round 1 asked: an 8-page paper that keeps its negative results, a re-scoped conformal guarantee, a learned-rule control, a transfer test. The remaining problems are of two kinds. Scope (self-defined gold, one vocabulary, one model family) is disclosed and is a reason to weigh the contribution as modest, not to reject. The reporting problems in 1.3 are corrections to the record (selection rule, false sentence on p. 7, lock commit, post-lock module change) whose numerical consequences are within the already-reported intervals; they must be made, and I would revert to 3 if they are not, because the paper's claim to rigour is what justifies acceptance of modest novelty.

---

## 3. Could a reasonable reviewer still reject on the following grounds?

### 3.1 Incremental novelty: yes
Triggers: "No ingredient is new (Section 2); we claim the combination" (p. 2); "our exactness result is thorough model checking (Bruns and Godefroid, 1999, 2000)" (p. 2); "conformal risk control ... underlies the certified tier" (p. 3); "the family is an evaluation of known aggregation semantics under the exact-determinacy constraint rather than a new rule" (p. 10); "taking a maximum over compiled leaves is close to CHiLS" (long version, p. 4). A reviewer who weighs ideas over contracts will reject on this, and nothing in round 2 changes the position.

### 3.2 Unsupported generalization: yes, but weaker than in round 1
Triggers: "Evidence exists for 80 COCO classes in the principal experiments" (p. 9); "The real ontology in our study is a single publisher's product taxonomy" (p. 9); "ran no study with human-authored task ontologies. We have no human three-state gold labels" (p. 9); "only Qwen-family models were available to us" (p. 10); "every benchmark draws its questions by the same procedure, and transfer to a different question distribution remains untested" (p. 10); the body's stronger wording "the operating points are not benchmark-specific tuning" (p. 8) rests on transfers that keep the target's calibrator and, in six of fourteen cells, the same member. The title still promises "User-Defined Ontologies"; no user defined one.

### 3.3 Weak experimental controls: no longer, with one exception
The learned rule and the transfer matrix remove the two specific control gaps I named. What a strict reviewer could still raise: the learned-rule features are the family's own values (p. 31), so the control is partly circular; the MLP explanation is wrong (2.4(d)); non-inferiority against own variants at one point (HV5-2, HV5-3b, p. 5); the tie-break order "fixed before the Stage B lock but after the inspected Stage A test split had shown hybrids ahead" (p. 5); gold defined by the system's semantics (p. 5). None of these is a blanket "weak controls" rejection.

### 3.4 Inaccurate reporting: yes, on three concrete items
Triggers: "On both development splits the deployed member tops the held-out ranking (Table 17)" (p. 7) against Table 17 (p. 26), where five members have higher held-out accuracy on PartialMix-V5; the selection rule "ties within a tenth of a point going to the earliest member" (p. 22) which, applied to Table 17, selects product and Gödel, not the deployed members; "hashed and committed, 3d4bd46, before any model output existed" (p. 5) where that commit is the V4 lock of 2026-10-14; "No change was made to any Stage B benchmark file, hypothesis or statistic after the lock" (p. 22) while the hashed decision module was changed after the lock and after the first attempt's PartialMix-V5 stage had printed; "the perceptron overfits the 1,240 development questions" (p. 33) while its development cross-validation accuracy was 92.9 %. Also: the abstract's "with 64.5 % and 90.2 % of its answers certified" (p. 1) describes the in-sample tier, and the Bool-V5 certificates carry a nominal bound of about 0.77 that the abstract and body never state. A reviewer who treats a protocol paper's protocol statements as load-bearing could reject on these; I treat them as required corrections because every alternative member is already reported and the conclusions do not move.

---

## 4. Remaining weaknesses, ranked, with the minimal next step

1. **Selection rule described is not the one executed on the confirmatory benchmarks (p. 4, p. 7, p. 22 vs Table 17).** Minimal step: state in Sections 3/4 and Appendix C that the locked confirmatory script deployed the full-development-accuracy maximiser with exact ties and the fixed order; delete "tops the held-out ranking"; add the item to the deviation list; report, in one sentence, what the pre-registered CV rule would have deployed (product: 97.8 %, Gödel: 94.2 %) with the already-published intervals; state that the post-hoc and split-tier runs used the CV rule. No new experiment is needed.
2. **The certified tier's bound is vacuous on the Boolean task.** Table 30 gives 0.77; the deployed Bool-V5 bound is unreported. Minimal step: report the deployed Bool-V5 mean bound; replace "loose" by "uninformative" where |leaves(f)|·α ≥ 0.5; either lower α for the Boolean task or drop the risk bound from the Boolean certificates and keep only the logical certificate there; move the abstract's certified shares to the split tier or qualify them.
3. **Wrong lock commit and incomplete deviation list (pp. 5, 21, 22).** Minimal step: cite the V5 lock commit and timestamp; add the post-lock `decide.py` change (with its value-identity check) as deviation (iv); add `family.py` to the hash list in the artefact.
4. **Gold is the authors' semantics; no human validation (p. 5, p. 9).** Unchanged from round 1. Minimal step: a 200-question three-state labelling study by two annotators on PartialMix-V5 reporting agreement with the supervaluation gold, especially on gold-UNKNOWN questions.
5. **Learned-rule control is a stacking over the family's values, and the MLP row is mis-explained (pp. 31–34).** Minimal step: add one learned rule whose features exclude the family's aggregation values (e.g. sorted leaf probabilities of the formula's leaves plus formula statistics); re-describe the MLP result as template shift, citing its DEV CV accuracy.
6. **Transfer keeps the target calibrator (p. 33) and the body overstates it (p. 8, "not benchmark-specific tuning").** Minimal step: add a row block where the source calibrator is transferred too; soften the body sentence to the Limitations' wording.
7. **Legibility of body tables and Figure 1.** Table 1 at 4–5 pt and Tables 2–4 at 7 pt are in the 8-page body. Minimal step: drop Table 1 from the body (one sentence suffices), set Tables 2–4 at 9 pt by removing the CI column from Table 3 (the CIs are in Appendix D), and redraw Figure 1 at single-column width with 8-pt labels.
8. **Scope: 80 classes, one taxonomy, Qwen only, templated concepts.** Minimal step: one non-Qwen 7B MLLM (e.g. LLaVA-OneVision or InternVL) as the leaf-evidence source on the two Stage B sets; evidence is cached per leaf, so this is one GPU-day.
9. **Residual loose ends.** "0.010 ms per question" (p. 18); W1 p95 11.25 s (Table 21); Table 18 order; registry placeholder; the "(Section 6)" pointer for the rule study (p. 22) that Section 6 does not contain; A4/A5 undefined in the body.

---

## 5. Inconsistencies, unsupported claims, unclear passages, broken references, page limit, layout

**Page limit.** Compliant: body ends p. 8 (line 688); Limitations p. 9; Ethics p. 11; references pp. 11–15; appendices pp. 15–34.

**Internal inconsistencies.**
- **I1 (p. 7 vs p. 26).** "On both development splits the deployed member tops the held-out ranking (Table 17)" vs Table 17: PartialMix-V5 deployed 97.67, five members at 97.83; Bool-V5 Gödel 93.15 within 0.1 of deployed 93.23 and earlier in the order.
- **I2 (p. 4, p. 22 vs Table 17).** The stated rule selects product and Gödel, not hybrid-product and frank:10. Confirmed in the locked script (Section 1.3).
- **I3 (pp. 5, 21).** "commit 3d4bd46" is the V4 lock (2026-10-14), not the Stage B lock (2026-10-20).
- **I4 (p. 22 vs artefact).** "No change was made to any Stage B benchmark file, hypothesis or statistic after the lock" omits the post-lock change to the hashed decision module.
- **I5 (p. 31 vs Table 30).** Split tier: Bool-V5 "certified error ... stays far below the mean bound" with a mean bound of 0.77; the statement is vacuous.
- **I6 (p. 6 vs Table 20, p. 28).** Section 5.1 cites "proof-guided acquisition saves 2.14 queries per question over prevalence order (HV3-1)" as a confirmatory Stage A result; Table 20 presents the same numbers (15.14, 13.00) under "Bool-V3 (post-hoc)". The caption should say the prevalence/proof rows are the HV3-1 confirmatory numbers and only the information-gain rows are post-hoc.
- **I7 (p. 23 vs Table 12, p. 25).** "removing the detector and the calibrator ... leaves PartialMix at 94.8 %": the two-source system is 94.5, so removal raises PartialMix accuracy; say so.
- **I8 (p. 33 vs result file).** "the perceptron ... overfits the 1,240 development questions": its development CV accuracy is 92.9 %; the 83.4 % on TEST is a template shift, not overfitting.
- **I9 (p. 27, Table 18).** Hypotheses listed HV5-2a, 2b, 1a, 1b, 1c, 3b, 3a, 4, 5a, 5b; not in numerical order (round-1 I6, unchanged).
- **I10 (p. 31, Table 30 vs p. 7).** The body attributes the split tier's member change to the half-A probabilities; part of it is that the split tier applied the CV rule and the deployed tier did not (Section 1.3).

**Unsupported or under-stated claims.**
- **U1 (p. 1, p. 7).** "64.5 % and 90.2 % of its answers certified": these are in-sample-tier shares; the Bool-V5 certificates carry an unstated nominal bound near 0.77.
- **U2 (p. 8).** "the operating points are not benchmark-specific tuning": supported only for member and thresholds with the target's own calibrator, within one question generator (Limitations p. 10 says so; the body does not).
- **U3 (p. 8, p. 33).** "A learned rule is thus indistinguishable from the family": the features are the family's values; and the MLP is behind with an interval excluding zero on three of four rows (Table 31).
- **U4 (p. 18).** "on every formula in our data takes 0.010 ms per question on average": unchanged from round 1 (U3); state what is timed.
- **U5 (p. 28, Table 21).** W1 two-source p95 11.25 s vs median 4.59 s unexplained (round-1 U6).
- **U6 (p. 5).** "every method is deterministic": still no sentence confirming identical outputs on re-run under 4-bit/bf16 batched inference (round-1 U5).

**Unclear passages.**
- **C1 (p. 3).** "(A4)" and "(A5)" are internal calibrator names, undefined in the body.
- **C2 (p. 31).** "This re-fit is post-hoc (exploratory, post-hoc (after the confirmatory run); not pre-registered)": a status string pasted verbatim; rewrite.
- **C3 (p. 22).** "(iii) a rule study on the V3 cached evidence (Section 6) preceded the lock": Section 6 contains no rule study; the pointer belongs to the long version.
- **C4 (p. 22).** "Operating points ... V5 configuration: grids and order as in Section 4" immediately followed by "Grids and selection (V5 configuration)" that repeats the grids; merge.
- **C5 (pp. 16–17).** Two paragraphs headed "Proof of Theorem 1" (A.2 exactness, A.4 conformance); label the parts.
- **C6 (p. 7).** "(mean nominal bound 0.22, loose against the observed error)": say which tier and that no Bool-V5 bound is given.

**Broken references.** None: no "??", every Table 1–32, Figure 1, Algorithm 1–5, Theorem/Proposition/Lemma number cited in the body resolves (checked by text extraction). Build log: one overfull hbox (4.1 pt) in Appendix A, cosmetic.

**Layout.**
- **L1 (p. 6).** Table 1 set at 4.3–5.4 pt in the body: illegible in print.
- **L2 (pp. 6–7).** Tables 2, 3, 4 at 6.7–7.0 pt in the body; below what the ACL template expects for table text.
- **L3 (p. 19).** Figure 1 at 4.3–5.2 pt text (unchanged from round 1 L2, now in the appendix).
- **L4 (p. 25).** Tables 10, 11, 12, 13 at 3.3–5.0 pt; Table 8 (p. 24) at 6.1 pt; Tables 14–16 (p. 26) at 5.8 pt.
- **L5 (pp. 30, 32).** Tables 27 and 29 are now rotated and set at 9 pt: fixed relative to round 1 (L3).
- **L6 (p. 21).** "[registry URL to be inserted by the authors]" placeholder remains (round-1 L4).

---

## 6. Fairness note

The paper concedes, in its own words, every negative result I would otherwise have found, and it added, in response to review, the three analyses I named as most useful, each labelled post-hoc and each run once on TEST. The one new problem in this round (1.3) was found because the paper publishes the table that exposes it (Table 17) and ships a locked script and archived stdout that let me determine what happened; that is the behaviour the protocol was designed to enable, and it should be corrected in the same spirit. I have not counted the scope limitations twice; they are reflected once, in generalization and significance.

---

## Round 2b — verification of the conditional corrections

Rebuilt artefacts checked: `/home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/paper_short/main.pdf` (39 pp.) and `/home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/paper/main.pdf` (92 pp.); new result file `GROUND_V5/results/v5_selection_check.json` (commit 8005475) consulted for the recomputed bound. Date: 2026-10-26.

### The four conditions

| Condition | Addressed | Where (conference PDF) | Verification |
|---|---|---|---|
| 1. Executed selection rule described and disclosed as a deviation, with the Gödel/product consequences | **Yes** | Section 3, p. 4 (lines 319–329): "the locked confirmatory script deployed the member with the highest full-development accuracy, exact ties broken by that order and then by name; the executed rule is what the results reflect, the cross-validated accuracies are reported as a diagnostic". Section 4, p. 5 (lines 431–438). Section 5.2, p. 7 (lines 569–578): "a locked-script bug, not a selection on test ... PartialMix-V5 would deploy product at the same test accuracy (97.8 % vs. 97.8 %) and Bool-V5 Gödel at 94.2 % against 94.4 % (deployed minus Gödel 0.22 [−0.26, 0.73]); the Stage A post-hoc selection coincides under both rules and no hypothesis outcome changes". Appendix C deviation (v), p. 23, including that the script was not modified and that the discrepancy was found by the second review. Table 18 caption, p. 32, repeats the consequence. | Consequences match Tables 2–3; the Stage A claim is true: on `v5_confirmatory_v3.json` both rules deploy hybrid_product (PartialMix) and frank:100 (Bool-V3). Appendix C also now states that `family.py` is not in the hash list (p. 22). |
| 2. False "tops the held-out ranking" sentence removed | **Yes** | The phrase no longer occurs anywhere in the PDF; Section 5.2 p. 6 (lines 529–531) now reads "The locked script deploys hybrid-product, the full-development maximiser (Table 18)". | Text search, 0 hits. |
| 3. V5 lock commit 6a379c0 / hash-file commit 78bf716 and the decide.py deviation listed | **Yes** | p. 5 (lines 466–469): "lock commit 6a379c0 with the hash file at 78bf716, 2026-10-20T02:47:28Z"; p. 22 (lines 1780–1783) same; deviation (iv), p. 23 (lines 1842–1857): decide.py changed after the lock on 2026-10-23, after the PartialMix-V5 stage of the first attempt had printed and before any Bool-V5 output, value-identical expansion verified on 15,084 cases (max difference 1e-15), analysis re-run from the start, first attempt's stdout archived. | Matches `PREREGISTRATION_HASHES_V5.json` and `DEVIATIONS_V5.md`. "3d4bd46" no longer occurs. |
| 4. Deployed Bool-V5 bound reported and called vacuous | **Yes** | Abstract p. 1 (lines 36–37): "(the conformal bound is vacuous on the Boolean task)"; Section 5.2 p. 7 (lines 588–593): "90.2 % of Bool-V5 at 95.9 % with a mean bound of 0.78 (range 0.20–1.0): a formula with 20 or more leaves has a bound of one at α = 0.05, so on the Boolean task the bound is vacuous for most certified answers"; Section 6 p. 8 (lines 684–690): "loose on the three-state task and uninformative on the Boolean one"; Limitations p. 9 (lines 756–759, 767–769) for both the deployed and the split tier. | 0.78 = 0.7777 in `v5_selection_check.json` (`bool_v5_deployed_tier/risk_bound_mean`, min 0.2, max 1.0). |

### Other items

- **MLP template-shift explanation: satisfactory.** p. 8 (lines 630–637): "the perceptron reaches 92.9 % in development cross-validation but 83.4 % on Bool-V5 test: a template shift, not overfitting that cross-validation could detect, since development uses templates T1–T3 and test T4–T12, so a learned rule must transfer across templates, which the family's formula-agnostic members do by construction." The 92.9 % matches `mlp_cv` in `v5_learned_rule_v5.json`. Section 6 (p. 8) now says the learned rule is not beaten "where it transfers across templates", which is the correct qualifier.
- **Layout fix (≥ 7 pt): satisfactory.** Measured by font extraction: no page of the conference PDF has more than 20 characters below 7 pt. The former 4–5 pt data table has left the body (now Table 5, Appendix D, p. 22); the Stage A summary (Table 1, p. 6) is reduced to the six pre-registered rows and set at about 8 pt; Tables 2–3 (p. 7) are at 7 pt, legible; Tables 10–13 and 14–16 in the appendix are no longer sub-7 pt; Figure 1 (Appendix B) is above 7 pt. Page 7 is full but not overfull; no "??" and all Table 1–33 citations resolve to captions.
- **Body still ends by page 8: yes.** Conclusion ends on p. 8 (line 715); Limitations begin on p. 9. The body gained about 27 lines from the disclosures and remains within the limit.
- **New problems introduced:** none of substance. Two cosmetic points: (i) the selection deviation is now stated three times in the body (Sections 3, 4 and 5.2) plus Appendix C and the Table 18 caption; one body statement with a pointer to Appendix C would read better, but redundancy is the safer error for a disclosure. (ii) The registry placeholder "[registry URL to be inserted by the authors]" remains (p. 22); this was not one of the four conditions and is a camera-ready item. The numerical claims I spot-checked in the rebuilt body (97.8/97.8, 94.2 vs 94.4, 0.22 [−0.26, 0.73], 0.78, 92.9 %, 2.14 queries, 64.5 %/90.2 %) all match the result files.

### Final overall score and recommendation

**Overall: 4 (weak accept), confirmed.** The four conditions are met in the text, not merely in the artefact: the executed selection rule is stated where the rule is first described, its consequences are quantified with the already-published intervals, the false sentence is gone, the provenance record is correct, and the Boolean-task bound is reported and labelled vacuous in the abstract, results, negatives and limitations. The remaining reasons not to go higher are unchanged and are matters of scope and novelty rather than correctness: gold defined by the system's own semantics with no human labels, one vocabulary and one model family, modest novelty by the authors' own account, and a certified tier whose guarantee is informative on only one of the two tasks. Criterion scores stand as in Section 2 (Novelty 3, Technical soundness 3, Mathematical rigor 4, Experimental validity 3, Baselines 4, Significance 3, Generalization 3, Clarity 3, Reproducibility 4).
