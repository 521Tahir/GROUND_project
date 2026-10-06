# Results, Discussion, Limitations — draft against the final numbers (Tables III–V)

All numbers below are copied from `reports/manuscript_tables.txt` (rendered from results JSON;
R1) and `reports/analysis_gx23/` (statistics). Five seeds per cell; every compared method runs
on Qwen2.5-VL-7B on the same benchmark files under the same frozen harness (ADR-006).

## 5.1 Hallucination (Table III)

GROUND-X is the strongest method in the matched block on two of seven columns (POPE-popular and MMHal) and ties the best on a third (POPE-adversarial). On POPE it
reaches F1 89.4 / 88.2 / 87.7 (random / popular / adversarial); the popular split is a clear
lead (+1.1 over MR-MKG, +2.4 over the backbone) and the adversarial split ties VCD (87.7 vs
87.6). Pooled POPE accuracy, 89.12 ± 0.55, exceeds every baseline with example-level paired
bootstrap 95% CIs excluding zero (backbone +1.54 [+1.06, +2.06]; VCD +0.66 [+0.12, +1.20];
OPERA +1.16; SPIN +1.58; MR-MKG +0.72; KG/Ontology-RAG +1.70), all significant after
Holm–Bonferroni. On AMBER (discriminative) GROUND-X reaches F1 87.4 ± 0.7, equal to the backbone's 87.4 ± 0.5 and
behind MR-MKG (88.2) and the VTI steering baseline (88.5); its existence sub-task is 96.1 vs 95.8
for the backbone while attribute (81.4 vs 81.7) and relation (68.8 vs 68.9) questions are
unchanged — those are answered by the language model alone under claim-parser v4.2.5 (§5.11,
E26). On MMHal it scores 4.0 ± 0.1, the best in the block.

GROUND-X does not win on captions. CHAIR_s / CHAIR_i are 32.4 / 16.6 against the backbone's
33.4 / 16.8: a one-point improvement in sentence-level hallucination and no change at the
instance level. OPERA (17.6 / 12.3), SPIN (23.6 / 14.7), the post-hoc verifier (28.3 / 15.2)
and KG-RAG (29.3 / 14.9) are all better on this metric. On POPE-random KG/Ontology-RAG (90.0 ±
2.0) is 0.6 above GROUND-X (89.4 ± 1.7), inside one seed-level standard deviation of both.

## 5.2 Reasoning (Table IV)

GROUND-X is within 0.33 pp of the backbone on all six reasoning sets (A-OKVQA 88.4, OK-VQA
71.6, GQA 60.1, ScienceQA-IMG 88.2, MMMU 53.0, MuSLR 58.8); no difference to the backbone
survives correction. Every other hallucination method in the block pays for its gains with
reasoning: VCD −1.8 to −7.0 pp, OPERA −0.5 to −10.2, KG/Ontology-RAG −2.3 to −23.2, SPIN −9.8
on OK-VQA. MR-MKG, a knowledge-retrieval method with a task-adapted checkpoint, leads the
knowledge-heavy sets (OK-VQA 75.3, GQA 63.5, ScienceQA 93.7, MuSLR 65.9); GROUND-X adds no
external knowledge and does not close that gap.

## 5.3 Consistency, certification, calibration (Table V)

Ontology consistency of generated captions rises from 30.9 (backbone) to 43.7 OCR-in, with
OCR-held at 99.1 and object-violation count 1.1 (backbone 1.6). Assertion-level certification
(Proposition 1, local exact certificate, margin 0.05) is 1.9 ± 0.6% of asserted concepts; the
consistently shuffled ontology certifies 0.2% at seed 0 and the random-geometry control is
reported in Table VII. Calibration is unchanged (ECE 0.071 vs 0.074; Brier 0.310 vs 0.310).

## 5.6 Backbone generality (Table VI; 5 seeds per cell)

GROUND-X is applied to LLaVA-1.5-7B with the same recipe (zero-shot lens at the DEV-selected
layer 28, AUC .936; claim fusion refitted on DEV, LM-only .869 → fused .888) and the same
frozen inference configuration per task. On Qwen2.5-VL-7B the additions move every
hallucination metric in the right direction (POPE-adv F1 86.3 → 87.7, CHAIR_s 33.4 → 32.4)
with reasoning unchanged (GQA 60.2 → 60.1, MMMU 52.7 → 53.0). On LLaVA-1.5 the effect is
small: POPE-adv F1 81.9 → 82.7 and POPE accuracy +0.4 pp, but the paired bootstrap over the
five matched seeds (5,000 questions) does not separate it from zero (95% CI [−0.4, +1.3]);
CHAIR_s 49.1 → 48.8 (four seeds; the fifth is running); GQA 59.0 → 58.5, a −0.5 pp change
whose CI [−0.9, −0.1] excludes zero before but not after Holm correction; MMMU 36.1 → 35.8
(CI [−1.3, +2.6]). We report this as measured: the mechanism transfers, but its margin on
LLaVA-1.5 is within seed noise on every metric, consistent with a weaker lens (AUC .936 vs
.95 on Qwen) and a language prior that the DEV-optimal fusion trusts more (a = 0.71 vs 0.54).


## 5.7 Geometry and ontology variants (Tables VIII–IX; stage-1 at 3 seeds, downstream at seed 0, stage-2 retrained per variant)

*Geometry (Table VIII).* Three of the five geometric variants cannot pass the fidelity gate
on any seed and therefore receive no stage 2: boxes alone (0.784; roles untrained), cones
alone (0.310; the gate measures box containment, which cones do not model), and the v1
product-form disjointness loss, which overflows to NaN at the first step in d = 128 (fidelity
0.000) — the defect that motivated rule R6 reproduced as a table row. The two variants that
pass (single space, no cones; fixed curvature) reach the same fidelity as the full geometry
(0.957 on every seed, because fidelity is a box-only measure) and, once retrained, the same
downstream numbers as the full model at the same seed: POPE-adv F1 85.6 / 85.9 vs 85.6, GQA
57.9 / 57.7 vs 58.1, MuSLR 59.2 / 59.2 vs 59.0, certification 1.8% / 1.9% vs 1.9%. Neither
cones nor learned curvature contribute to the reported results; we say so rather than claim
otherwise.

*Coverage and corruption (Table IX).* Ontology coverage is load-bearing: with 25%, 50% and
75% of the T-Box, POPE-adv F1 at seed 0 is 82.9, 81.4 and 85.1 against 85.6 for the full
T-Box, in-vocabulary consistency (OCR-in) drops from 43.4 to 33.8 / 32.2 / 39.6, and
certification collapses (0.0%, 0.1%, 1.8% vs 1.9%); GQA and MMMU move by at most 0.5 pp.
Axiom corruption (10% / 20% of axioms rewritten) leaves POPE-adv F1 at 86.0 / 85.8 and
reasoning unchanged, raises OCR-in to 44.4 / 46.2 (the corrupted axioms are the ones being
satisfied) and lowers held-out consistency to 98.6 / 97.8, and *raises* the certification
rate to 4.5% and 12.5%. This is the
expected and important property of the certificate: it certifies consistency with the
T-Box it is given, so a corrupted T-Box hands out more certificates, not fewer. Certification
rate is therefore meaningful only together with the ontology-quality audit (§5.1 of the
ontology section), and we report it as such.

## 5.8 Cross-domain transfer (Table XVII; medical VQA)

*Setup.* GROUND-X is moved to radiology VQA with a domain ontology: a 480-concept medical T-Box
compiled from SLAKE's released knowledge graph and training-split labels (UMLS requires a licence
and is not used). Every row uses the Qwen2.5-VL-7B backbone; ontology-using baselines receive the
same medical T-Box. Nothing is selected on a test split: 202 of 203 VQA-RAD test images also occur
in its training split, so all VQA-RAD training rows on those images are excluded everywhere, and
SLAKE's English splits are image-disjoint.

*Zero-shot transfer is a null result.* With the training-free lens and a DEV-fitted fusion, GROUND
matches the backbone (VQA-RAD 55.6 vs 56.3; SLAKE 52.9 vs 53.0; both n.s.): the lens separates
present from absent findings poorly on radiology (DEV AUC 0.79 vs 0.95 on COCO) and the fusion
defers to the language model.

*With in-domain evidence and ontology-structured abnormality claims.* Two changes (METHODOLOGY
4.2.4) make the mechanism effective on SLAKE. (i) The ABox evidence comes from the method's own
region head trained on SLAKE training masks and yes/no answers; the fusion weights are
cross-fitted — five heads, each scoring only the training images it did not see (1,018
out-of-fold questions; existence accuracy 79.2% LM-only → 87.8% fused, abnormality 81.8% →
85.3%, 10-fold CV). (ii) Abnormality questions ("Is the liver healthy?", "Does this image look
abnormal?") are answered as ontology claims: the evidence is the strongest ABox support among
concepts subsumed by *abnormality* that the T-Box locates in the asked organ or any of its parts.
On the SLAKE test set GROUND reaches 54.5 ± 0.1 (5 seeds), +1.5 over the backbone (paired
bootstrap CI [+0.5, +2.6], Holm p = 0.008) and +0.1 over OPERA, the strongest baseline (n.s.);
the whole gain is on closed questions (77.3 vs 73.6 backbone, 74.0 OPERA). On VQA-RAD, whose
images come from a different source, the SLAKE-trained evidence does not transfer: on VQA-RAD DEV
the claim path loses to the LM alone (28 vs 33 of 45), so it is disabled there, as is AGCA (DEV
55.04 off vs 54.90 on); GROUND then ties the backbone (56.1 vs 56.3, 4 of 451 answers differ,
n.s.). On ScienceQA with the general T-Box GROUND equals the backbone (88.2) and trails MR-MKG
(93.7).

*Reading.* The domain ontology helps where the image evidence is in-domain, and it helps through
the ontology: the abnormality claims that carry most of the SLAKE gain are answered by subsumption
and located_in reasoning over the T-Box. Two caveats bound the claim: the evidence head uses SLAKE
training annotations the zero-shot baselines do not see, and the margin over OPERA is within noise.

## 5.9 Error analysis of the claim path (Table XIX; seed 0)

Every test question on which the deployed configuration fires a claim was re-run with the
frozen configuration and instrumented (LM margin m, claim evidence e, fused P(yes), the image
ABox and the axioms used); the re-run reproduces the stored predictions on 100% of questions.
On POPE the claim path covers 96.6% of the questions (966/1,000). Against the backbone on the
same questions it fixes 31 answers and breaks 7 (net +24, which is exactly the 2.4-point
accuracy difference between the two seed-0 runs); 98 questions are wrong under both. Of the 7
broken answers, 5 are evidence false alarms (an absent object with evidence ≥ 0.5), 1 is an
evidence miss and 1 a fusion error (evidence on the right side, fused answer wrong), so the
residual errors are dominated by the image evidence, not by the ontology or the fusion rule. On
SLAKE the claim path covers 20.7% of the questions (220/1,061: 150 existence, 70 abnormality);
it fixes 25 and breaks 8 (net +17; existence +10, abnormality +7); the broken answers are 5
evidence misses and 3 false alarms, with no fusion error. The 98 (POPE) and 35 (SLAKE) questions
that both systems get wrong bound what better evidence could add.

## 5.10 Qualitative analysis (Fig. 10; reports/qualitative_cases.md)

> G09 (2026-10-05, chair_audit/): the caption panel (Fig. 8) is regenerated from the deployed run `E54_ground_gx23c8_captions_n500_s0`
> vs the backbone: 70 images corrected, 62 introduced, 88 both, 280 neither (marginals 31.6 % / 30.0 % = the seed-0 CHAIR_s).
> The legacy counts 58 / 59 / 100 / 283 are seed 0 of `E19_ground_gx23` (31.6 / 31.8). No GROUND run has CHAIR_s near the
> manuscript's 24.4; five-seed values: backbone 33.4 ± 2.1, legacy 32.4 ± 2.6, deployed 32.8 ± 1.7.
> G06 (2026-10-03): the POPE panels are regenerated from the corrected-runtime analysis `E24/E24_gx23c_pope_analysis_s0`
> (961 bare existence claims under the v4.2.5 parser; outcomes from the live re-run): corrected 32, broken 6, both wrong 97,
> both right 826. Displayed conflicts are Eq. (7) raw scores in [0, 1]; the legacy "conflict mass" values were summed
> evidence (up to 19.2) and are superseded. Only 2 of 961 answers differ between the legacy and corrected runtime.


Cases were drawn by a rule fixed in advance (scripts/make_qualitative.py): for POPE and SLAKE, two
questions per outcome — fixed, broken, both wrong — sampled with seed 0 from the instrumented
re-run; for captions, two images per direction where one system's caption contains a CHAIR object
absent from the annotations and the other's does not. Each panel shows the image ABox (entity
boxes, concepts, posteriors), the fusion inputs and the ontology facts the decision used.

*How GROUND fixes answers.* On POPE the fixed cases are existence questions where the backbone
says "no" and the ABox holds strong evidence for the queried concept (skis: e = 0.96 overrides an
LM margin of −1.62; fused P(yes) = 0.51). On SLAKE the abnormality claims show the ontology at
work: "Are there abnormalities in this image?" is answered "yes" (backbone: "no") because *lung
cancer* ⊑ tumor ⊑ abnormality is evidenced in the image (ê = 1.0), and "Does the lung look
healthy?" is answered "yes" (backbone: "no") because none of the 23 abnormality concepts the T-Box
locates in the lung has evidence (strongest: pneumonia, ê = 0.15).

*How it fails.* The POPE failures are evidence false alarms: a backpack (e = 0.91) and a bench
(e = 0.58) are asserted where none exists — the same category that accounts for 5 of the 7 broken
POPE answers in Table XIX. The panels also expose noise in the zero-shot ABox: entities typed with
non-object concepts ("a", "yellow", "length") appear and enter disjointness conflicts. On SLAKE,
"Is the lung healthy?" (gold: no) is answered "yes" because the detector found no entity and the
generic findings that could be present (nodule, mass, effusion, infiltrate) carry no located_in
axiom in the medical T-Box, so the claim cannot see them — an ontology-coverage gap with a direct
fix. The ABox localisation is coarse even when the answer is right: in the "lung looks healthy"
case, "liver" boxes are placed over lung and spine regions. The both-wrong cases are those where
the language prior is strong and the evidence agrees with it (a laptop missed with LM margin
−3.87) or where the evidence itself is wrong (a trachea asserted with ê = 0.96).

*Captions.* All four caption cases drawn by the rule turn out to be CHAIR lexical matches rather
than object hallucinations ("teal and orange accents", "a large orange carrot", "ball boys", "an
orange-colored serving tray"): at the level of individual captions, the differences between GROUND
and the backbone that CHAIR registers are dominated by its word matching, consistent with the small
CHAIR effect of the span-level brake in Table III.

## 6 Discussion

*Where the gain comes from.* The measured gains are on existence claims (POPE, AMBER
existence, MMHal) and are produced by the image ABox: a zero-shot lexical lens on layer 27
labels visual cells with ontology concepts, the T-Box lifts and constrains those labels, and a
DEV-fitted logistic rule fuses the resulting evidence with the LM's own yes/no margin
(Eq. 23′). Two controls separate the ontology's two contributions (Table VII, 5 seeds).
The consistently shuffled control (geometry and axioms permuted with one map, retrained)
loses 1.6 pp POPE accuracy (CI [1.1, 2.1]) and 0.9 CHAIR_s (AMBER 87.2 vs 87.4, within noise), and
certifies nothing: the T-Box logic is load-bearing where it acts. The random-geometry control (boxes and
cones destroyed at load, logic kept) reproduces the full model's POPE answers question for
question and also certifies nothing: the compiled geometry is the certification substrate and
contributes no QA accuracy of its own. The pooled cell evidence, which is ontology-blind,
carries the rest of the gain over the backbone. Steering (POES) and axiom-gated attention
(AGCA) are inert at inference on the claim path and steering hurts captions; both are switched
off in the deployed configuration and reported as such.

*Causal control.* Editing a single axiom (`zebra ⊑ animal → vehicle`) moves the evidence for
the dependent claims by −0.22 / +0.18 and leaves 160 unrelated claims at exactly 0.000; the
answer-level effect is small (ΔP(yes) ≈ +0.01) because the DEV-optimal fusion trusts a
confident language prior. The ontology therefore steers decisions at the margin, not against
the model's certainty.

*Cost (Table XI, measured).* GROUND-X is single-pass. On the E11 protocol (batch 1, 20 COCO
images, 256 new tokens, idle A6000) the deployed inference path (METHODOLOGY 4.2.3) has a
prefill of 338 ms vs 197 ms for the backbone and decodes at 37.9 ms/token vs 25.1 (VCD 50.0,
OPERA 66.1, SPIN 28.9, post-hoc verifier 36.4), i.e. 1.5× the backbone per generated token
and 1.6× in wall-clock per image (VCD 2.1×, OPERA 1.5× — its beam search stops earlier —
SPIN 1.0×), with peak memory 17.0 GB vs 15.6 — cheaper per token than VCD and OPERA, on par
with the post-hoc verifier, and dearer than SPIN, whose head suppression is nearly free. Attribution (same protocol): with the CRD and
all OMP hooks disabled the model decodes at 29.4 ms/token (1.25× wall-clock), so essentially
the whole overhead is the per-step ontology routing/projection at the final OMP layer plus the
span-level S-CRD scan (S-CRD off: −6 ms/token) and bucketed CRD (−4 ms/token); the two AGCA
layers are negligible. An earlier implementation computed the POES pullback gradient at every
OMP layer even though the deployed steering step is zero (120.5 ms/token, 4.9×), and routed
all eight OMP layers although only the final layer's routing is read (62.7 ms/token, 2.6×);
both are kept as rows of Table XI. Removing that dead computation changes no output (DEV presence 600/600 and
captions 200/200 predictions identical, `reports/stats/e11/`), so every accuracy cell in
Tables III–VII stands. The remaining overhead over the CRD-and-hooks-off floor (29.4 ms/token) is the
final-layer routing plus the S-CRD scan; vectorising S-CRD is an engineering follow-up.


### 6.x What the reviewer-round experiments change (2026-09-30)

Three findings narrow the claims. (i) *Held-out generalisation is not shown.* Under the strict
extractor the declared-pair OCR-held saturates at 100% for every method, and the activated
evaluation (Table XX) finds that GROUND-X violates held-out disjointness at the same rate per
assertion as the backbone (1.45% vs 1.41%); its higher conditional consistency comes from
asserting fewer objects. The consistency gain GROUND-X does show (OCR-in 68.4 vs 44.2) is on
axioms available at inference, produced by the span-level decoding constraint. (ii) *Fewer
hallucinated objects, fewer objects.* S-CRD lowers CHAIR by suppressing mentions (object recall
68.5 → 64.0, Table XXI); the method trades informativeness for precision. (iii) *The gains come
from the symbolic path, not from steering.* POES is deployed at zero scale, AGCA and the router
mode are inert (Tables VII, X, XV), the random-geometry control reproduces the POPE answers, and
the no-T-Box-reasoning control (E29) isolates how much of the POPE gain the calibrated lens and
fusion alone provide. The positive results that survive: POPE (+1.54 pp accuracy, image-clustered
CI [+0.78, +2.36], all partitions' F1 positive, adversarial not significant after Holm),
POPE-popular/MMHal leads in block A (AMBER is level with the backbone after the parser correction), OCR-in/OVC, ScienceQA/MMMU no degradation (all six
reasoning benchmarks non-inferior at 1 pp), and cost (1.58× the backbone against 2.09× for VCD).
The image-overlap audit (Table XXIII) shows the POPE gain is unchanged on images that never
entered the instruction mixture.

## 7 Limitations

1. Captions: GROUND-X does not compete with decoding-time caption methods on CHAIR; the span
   brake removes about one sentence-level hallucination in thirty.
2. Category-level claims: on a hypernym DEV set (animal, vehicle, food, …) the corrected
   hierarchy adds nothing measurable; the language model already answers those.
3. Knowledge: reasoning is preserved but not improved; retrieval methods lead knowledge sets.
4. Certification is exact but rare (1.9% of assertions at margin 0.05); most asserted
   concepts do not realise their full closure in the learned geometry.
5. Backbones: the headline comparison is on Qwen2.5-VL-7B; GROUND-X transfers to LLaVA-1.5-7B
   (Table VI) but its margin there is within seed noise. InternVL2.5 and larger (≥32B) backbones
   were not run (separate software stack; 48 GB cards).
6. Medical transfer (Table XVII): the SLAKE gain relies on an evidence head trained on SLAKE
   training annotations that the zero-shot baselines do not see, and does not carry to VQA-RAD's
   different image source, where the claim path is disabled by its DEV split. The medical T-Box is
   built from SLAKE's released knowledge graph, not UMLS (licence).
7. Human evaluation (Table XVI) has not been run: the blinded 200-item pack is prepared, but the
   study needs three independent annotators; no automatic proxy is reported in its place.
8. The claim path answers only existence and abnormality questions; every other question is
   answered by the backbone unchanged, which bounds the attainable gain on mixed benchmarks.

13. **Saturated entailment cones.** The learned curvatures are small enough that the cone half-aperture clamps to 90°
    for 94.5% of parent concepts (E46), so the hyperbolic cone constraint is satisfied as a half-space test. Hierarchy
    is enforced by the Euclidean boxes (95.5% exact ⊑ satisfaction); the cones contribute no measurable downstream
    effect (E08 single-space = full product). A curvature floor or a norm regulariser would be needed for the cones to
    carry information, and that is left for future work rather than changed post hoc.

## 5.4 Scaling of the compatibility kernel (Table XII)

At |C| = 1k the dense N×N compatibility takes 102.8 ms and 7.4 GB per AGCA call and is out of
memory from 10k concepts upward; sparse top-m gathering costs 40–48 ms and 3.9–4.0 GB at every
size; the rank-64 signature factorisation used by GROUND-X costs 0.14–0.28 ms and under 0.1 GB
from 1k to 100k concepts, i.e. the kernel is effectively independent of ontology size.

## 5.5 Ablations and ontology controls (Table VII; controls at 5 seeds, ablations at 3)

*Controls.* The consistently shuffled ontology (geometry rows and axioms permuted with one
map, retrained under the same recipe, same frozen inference configuration) scores 87.5 ± 1.1
POPE accuracy against 89.1 ± 0.6 for the real ontology: a paired bootstrap over the five
matched seeds (5,000 questions) gives Δ = +1.6 pp, 95% CI [+1.1, +2.1], Holm-adjusted
p < 10⁻⁴, Cohen's d = 1.77. AMBER discriminative F1 does not separate the two (87.2 ± 0.8 vs
87.4 ± 0.7), and the certificate collapses: 0.0% of assertions certify under the shuffled
T-Box against 1.9% under the real one, because no emitted concept sits in a box that is
consistent with its permuted axioms. GQA (60.2 vs 60.1, CI [−0.4, +0.1]) and MMMU (52.7 vs
53.0, CI [−0.1, +0.4]) are unchanged, so the hierarchy is load-bearing exactly where it acts
(existence claims and their certification) and nowhere else.

The random-geometry control separates the two things the ontology contributes. It destroys
the compiled geometry at load time on the *real* checkpoint (boxes and cones re-randomised;
the symbolic T-Box, the lexical lens and the fitted fusion untouched). On POPE its predictions
are identical to the full model's on every question (5 seeds, 5,000 questions, 0 differing;
accuracy 89.1 vs 89.1), AMBER F1 is 87.7 vs 87.4 (5 seeds), and certification again collapses to 0.0%.
So the existence-QA margin over the shuffled control is carried entirely by the symbolic
path — lexical evidence lens, T-Box logic in the ABox, claim fusion — and the compiled
geometry is what the certificate, and only the certificate, needs. We state this plainly:
the mixed-curvature geometry is the certification substrate, not the source of the
hallucination gains, which is also why the two geometry-reading steering modules (POES, AGCA)
are inert on these benchmarks.

*Ablations.* Removing the fused claim rule drops POPE accuracy from 89.1 to 87.5 and
adversarial F1 from 87.7 to 85.7 (three seeds) while AMBER stays at 87.2 — the whole POPE
margin over the shuffled control is the claim path, and on AMBER no GROUND configuration (full,
shuffled, random geometry, no fusion, POES on, AGCA off, no T-Box reasoning) moves F1 outside
87.2–87.7. Switching pullback steering on
(89.3 / 88.0) or axiom-gated attention off (89.1 / 87.0) changes nothing beyond seed noise;
at inference the claim path is the active component and the two steering modules are inert
on these benchmarks (their cost is now correspondingly small, §5.4). The router-quality
probe (Table XV) says the same thing from the other side: feeding the OMP router gold
concepts or random concepts at inference changes POPE-adv F1 (86.9 / 86.9 / 87.1), GQA
(59.8 / 59.7 / 59.8) and CHAIR_s (32.7 / 32.7 / 32.5) by less than seed noise, because
existence answers are decided by the lens-based claim path and captions by S-CRD over the
image ABox, neither of which reads the router. Removing the span-level
S-CRD raises CHAIR_s from 32.4 to 33.9 (three seeds), so the caption-side brake carries a
small but consistent share of the CHAIR result. The shuffled-ontology CHAIR cells and the
random-geometry control are running.

## 5.11 Canonical reproduction and cross-table consistency (E31; docs/PAPER_RECONCILIATION.md)

Every table in this document is rendered by one program from the run JSON files, and the
renderer now registers every cell it prints: 582 cells, 24 (method, benchmark, metric) keys that
appear in more than one table, 0 keys that render differently anywhere; `verify_results.py`
fails on any such conflict. The discrepancies of the earlier draft (CHAIR_s 24.4 vs 36.4, GQA
61.4 vs 62.4, OCR-held 99.3 vs 99.0, the Table-9 deltas) were all legacy or hand-carried
values; the canonical cells are 32.4±2.6 (CHAIR_s), 60.1±1.1 (GQA) and 99.3±0.3 (backbone
OCR-held, legacy extractor). The post-hoc DL verifier is a generate-then-filter baseline:
sentences containing a detected disjointness violation are deleted, which is why its CHAIR
improves while its yes/no answers equal the backbone's.

## 5.12 Consistency re-scored with the strict extractor (E44; Table V)

Inspecting the violations that the ontology-consistency extractor counted showed that most of
them paired a determiner or an attribute noun with the following noun ("a"+"white",
"white"+"plate") — not inconsistencies of the caption. A strict mode (both concepts physical
objects, not stop-listed) was added for all methods and every saved caption run was rescored
against the deployed ontology split (Table V; the legacy numbers are kept as Table V-legacy).
Under the strict extractor GROUND-X reaches OCR-in 68.4±1.8 and OVC 0.4 against 44.2±1.3 / 0.9
for the backbone, 66.0 / 0.5 for OPERA (whose captions are half as long) and 45.3 for the
shuffled-ontology control; without S-CRD the value is 52.5, so the consistency gain is the
span-level decoding constraint's. OCR-held is 100.0 and OVC-held 0.000 for every method: the
held-out axioms are never exercised by any caption (§5.13).

## 5.13 Activated held-out constraints (E36; Table XX)

Table XX replaces the saturated OCR-held with an evaluation restricted to generations that
exercise a held-out axiom. Held-out axioms that are entailed by T_train under EL⊥ closure
(34 of 909 subsumptions, 1 of 829 disjointness pairs; E34) are excluded first. The table reports,
per method, the fraction of captions that mention a concept under a held-out disjointness family,
the number of extracted assertions that touch such a family, the violations, the violation rate
per assertion opportunity, consistency conditional on eligibility, and the number of distinct
held-out axioms ever activated; for subsumption it reports the is-a assertions whose subject lies
under a held-out C ⊑ D and how many are correct or violating. Role axioms cannot be exercised by
the assertion extractor and are reported as 0 activated. Every method's captions are eligible
(the held-out families include high-level concepts), and every method violates some held-out
disjointness: the backbone produces 42.0 violating assertions per 500 captions out of 2,982
opportunities (1.41% per opportunity), GROUND-X 27.0 out of 1,858 (1.45%), OPERA 24.4 / 1,663
(1.48%), the post-hoc verifier 24.8 / 2,123 (1.17%), KG/Ontology-RAG 30.6 / 2,488 (1.23%), the
shuffled control 38.0 / 2,782 (1.37%). GROUND-X's higher consistency conditional on eligibility
(95.1% vs 92.6% of captions) is therefore a consequence of asserting less (19.9 vs 24.8 concept
mentions per caption), not of fewer violations per assertion: on axioms it has never seen, the
method does not generalise, and we say so. The 4–7 distinct held-out axioms activated per method
and seed also show why the declared-pair OCR-held of Table V is uninformative. Subsumption
axioms are almost never exercised by is-a assertions in captions (≤ 0.8 per 500).

## 5.14 Statistics v2 (E39; Table XXII)

With the bootstrap unit changed from the question to the IMAGE (POPE has several questions per
image), GROUND-X's POPE accuracy gain over the backbone is +1.54 pp [+0.78, +2.36], p < 1e-4
after Holm correction over the 34 tests of the family; the per-partition F1 gains are +2.47
(random) and +2.39 (popular), both significant, and +1.37 (adversarial), which is not significant
after correction (p_Holm 0.46). Against the closest strong baselines the accuracy gain is
significant over OPERA, SPIN, KG/Ontology-RAG and the post-hoc verifier, and not significant
over VCD (+0.66 [−0.04, +1.39]) or MR-MKG (+0.72 [−0.10, +1.57]); on the adversarial partition
GROUND-X ties VCD (−0.02). For the six reasoning benchmarks the claim is non-inferiority, not
improvement: with a 1 pp margin the lower CI bound of Δ exceeds −1 pp on all six (GQA −0.16
[−0.42, +0.08], A-OKVQA −0.06, OK-VQA −0.09, MuSLR −0.06, ScienceQA +0.08, MMMU +0.33
[0.00, +0.68]); none is a significant improvement. Seed semantics: GROUND seeds change Stage-2
initialisation/data order and the seeded evaluation subset; frozen greedy baselines vary only
through the evaluation subset.

## 5.15 Accuracy–hallucination–informativeness trade-off (E42; Table XXI)

S-CRD lowers CHAIR by suppressing object mentions: GROUND-X captions contain 2.44 COCO-object
mentions vs 2.62 for the backbone at the same length (152 words), so object precision is
83.4 vs 83.2 but object recall falls from 68.5 to 64.0 and object F1 from 75.1 to 72.5. This
is a loss and we report it as such; OPERA's lower CHAIR comes with recall 47.1 at half the
length. No method refuses to caption.

## 5.16 Image-level overlap between the instruction mixture and the benchmarks (E40; appendix table)

Comparing perceptual hashes of the 5 seeds' Stage-2 mixtures with every evaluation image found
overlap that a question-level split cannot see: A-OKVQA train (COCO-2017 train) and GQA train
(Visual Genome) contain COCO val2014 images, so 547 of the 4,014 POPE question images and 275 of
the 2,444 caption images across seeds also appear in some seed's mixture (with different
questions); OK-VQA (1,633 of 4,017, mostly other questions on the same COCO train2014 image),
ScienceQA (1,354 of 1,940, images reused across its own train/test questions) and MuSLR (101) are
affected too; GQA, MMMU and AMBER are essentially clean (Table XXIII). E40b rescores GROUND-X and the
backbone on the overlapping and the clean images separately: the POPE accuracy gain is +1.48 pp
[+0.97, +2.02] on the 4,316 clean question images and +1.90 [+0.29, +3.65] on the 684 overlapping
ones, so the overlap does not produce the result; on OK-VQA, ScienceQA, A-OKVQA and GQA the
deltas are within ±0.2 pp on both subsets, on MuSLR the overlapping subset is slightly negative
(−0.89 [−1.78, −0.22], n=450) and the clean one flat; the per-image CHAIR_s difference is
+1.26 [−0.72, +3.29] on clean images (positive favours GROUND-X). The GROUND modules never see
benchmark questions or answers; the overlapping images entered training with other questions.
The mixture loader will exclude these images in the next revision.

## 5.17 Trainable parameters and training cost (E43; Table XI-b)

GROUND-X trains 20.7 M parameters (router delta 2.18 M, projection 0.92 M, AGCA 15.4 M, visual
router 2.18 M) on the frozen 8.29 B backbone; the 11.6 M geometry stays frozen in Stage 2 and the
3.9 M compatibility signatures are fitted offline; 13.8 M write-back matrices are allocated but
have no gradient path under the deployed pullback steering. Stage 1 takes 0.43 h per seed and
Stage 2 3.5–7.8 h per seed on one A6000 shared with other jobs.

## 5.18 Ontology audit and clean-reference fidelity (E34/E41; Table IX-b)

The v23c holdout contains axioms that T_train entails (34 ⊑, 1 ⊥, 103 roles) — a transitive or
inherited consequence of protecting ancestor chains; they are excluded from §5.13 and the split
procedure will be tightened. No concept is unsatisfiable, also after propagating
unsatisfiability through role fillers and subsumption. Measured against its own T-Box every
reduced or corrupted geometry has high fidelity (cov25: 0.999), but against the CLEAN deployed
T-Box the same geometries realise only 0.316 (cov25), 0.554 (cov50), 0.770 (cov75), 0.884
(cor10) and 0.816 (cor20) of the true axioms, versus 0.954 for the deployed geometry — which is
what the corruption experiment measures. A 300-axiom stratified audit pack (100 per axiom type,
with the CORRECT / TYPICAL / WRONG protocol) is written for annotators. The role translation's
expressivity limit is quantified (E34b): 1,518 of 5,489 (concept, role) pairs have two or more
fillers and 230 of them (1,442 triples, almost all hasPart) have closed-disjoint fillers that a
single translation cannot realise; several of these expose inverted ConceptNet HasA directions
("leg ⊑ ∃hasPart.table"), i.e. role axioms encode typical associations, not universal
restrictions, and are reported as such.

9. **Held-out axioms.** The activated evaluation (E36) shows no reduction of held-out
   disjointness violations per assertion; the method's consistency gains are confined to axioms
   present at inference. 34 ⊑, 1 ⊥ and 103 role axioms of the v23c holdout are entailed by
   T_train and had to be excluded; the split procedure will be tightened.
10. **Extractor-defined consistency.** OCR/OVC depend on a lexical assertion extractor. Its
   previous version counted determiner/attribute compounds as violations; the strict version
   only sees adjacent object–object compounds and is-a patterns, so it under-counts real
   violations and cannot see role assertions.
11. **Informativeness.** S-CRD reduces object recall by 4.5 points (Table XXI).
12. **Instruction-mixture image overlap.** 11–14% of POPE and caption images and most OK-VQA /
   ScienceQA images also occur (with other questions) in the Stage-2 mixture; subset analysis
   shows the deltas unchanged on clean images, but a stricter image-level split is due.

## 5.19 Entity-coherent existence score (E33; DEV only)

The reviewer's alternative to Eq. 47 — evidence and disjointness conflict taken from the same
entity, s = max_k[q(C|e_k) − λ·conflict(C,e_k)] with the pooled fallback as its own candidate —
was fitted and cross-validated on the same 1,200 DEV presence questions as the deployed rule.
Its conflict term fires on 313 questions instead of 20, but fused accuracy is 0.9308 at λ = 0
(identical to the deployed rule, whose accuracy is 0.9308 at every λ) and 0.9283 at λ = 0.5 or 1;
evidence alone is 0.833 vs 0.838. The deployed formulation is kept; the disjointness-conflict
term is, on this data, nearly inert either way, which is consistent with the random-geometry
control and with E29.

## 5.20 Matched controls: no T-Box reasoning, oracle ABox, LoRA-only (E29, E37, E35; Table VII)

The reviewer's visual-lens-only control answers the central causal question directly. With the
same checkpoints and lens but no hierarchy lift, no disjointness-conflict term in the claim score
(λ_c = 0) and none in the span penalty (γ_O = 0), and the fusion rule refitted on DEV with the flat
evidence, POPE accuracy is 89.2±0.6 against 89.1±0.6 for the full model (adversarial F1 88.0 vs
87.7) and AMBER F1 87.4 vs 87.3. The POPE and AMBER gains over the backbone are therefore produced
by the calibrated object-presence evidence of the lexical lens fused with the language model's
belief; the T-Box contributes nothing to them. Its measurable contribution is on open generation:
CHAIR_s 33.3 without the ontology terms vs 32.4 with them (33.9 without S-CRD altogether), i.e.
about 0.9 points from the lift and the conflict penalty, and the strict-extractor consistency
gain of §5.12. Replacing the lens ABox by gold COCO instance boxes (oracle ABox, 3 seeds) gives
POPE accuracy 89.0±0.9 and CHAIR_s 31.1±2.1: better evidence does not raise POPE further, which
means the remaining POPE errors are not ABox errors, and lowers CHAIR_s by 1.3. A LoRA adapter trained on the same 12k mixture with no ontology modules (3 seeds) reaches GQA
63.8±1.1 and MMMU 53.9±0.4 — above GROUND-X's 60.1 / 53.0 and the backbone's 60.2 / 52.7 — but POPE
accuracy 87.9±0.8 with adversarial F1 84.4±2.6 (backbone 86.3) and CHAIR_s 34.7: generic adaptation on
this data buys task accuracy and costs hallucination resistance, so it does not explain the POPE gain.
Replacing the energy pullback by a learned gated write-back of the same size (the generic correction
module, 3 seeds) gives POPE 89.4±1.2 / adversarial F1 87.6±3.5, GQA 60.8±1.2, MMMU 52.5±0.3 and CHAIR_s
32.2 — indistinguishable from the deployed model, as expected when the steering branch is inert at
inference and the gains come from the symbolic path.

## 5.21 Certification v2 (E32; Table XXV)

The local certificate is sound but sparse. On 200 captions per seed, 2.1±0.6% of asserted
concepts pass the four local conditions at margin 0.05 (shuffled and random geometries: 0.0%),
which is 0.7% of all concept mentions. Because so few assertions are certified, only 0.2
mention scopes per 200 captions contain two or more certified assertions, the entity-level check
finds no inconsistent group, and no certified assertion names a COCO category, so the factual
accuracy of certified assertions cannot be measured (uncertified assertions: 89.4% factual on the
checkable ones). The reviewer's Dog(e) ∧ Vehicle(e) failure mode is therefore excluded only
vacuously; the honest statement is that the certificate currently covers too little of a
generation to serve as a guarantee about it. Role axioms are not certified.

## 5.22 Direct evaluation of the ABox and the router (E37; Table XXIV)

Measured against COCO instance annotations on the 500 CHAIR images, the lexical lens is a good
ranker and an over-confident detector: AUC 0.959 for image-level category presence, but ECE 0.133,
and at the deployed entity threshold (τ_e = 0.71) precision 39.6% at recall 81.2%. Entities are cell
clusters, not boxes; 29% of them carry a COCO-typed concept, and of those 26% have their centre
inside a gold box of a compatible category, while 17% of gold instances are covered by at least one
entity centre and 5% by two or more (splits). Hierarchy lifting behaves as designed (ancestors of a
detected category are themselves detected in 89% of cases) — which also propagates the lens's false
positives upward. The router, audited on the backbone's own captions at the decoder position that
emits each lexicon mention, puts the mentioned concept first in 50.8% of cases and in its top-8 in
81.2% (53.3% / 84.5% at the first token of a mention); its applicability gate is high before mention
tokens (mean p_t 0.93) but still above 0.5 at 60% of non-mention positions, so abstention is weak.
Replacing the lens by gold boxes (oracle ABox) does not raise POPE (89.0 vs 89.1 accuracy) and lowers
CHAIR_s by 1.3, so the remaining POPE errors are not grounding errors, whereas caption hallucination
is still limited by grounding quality.

## 5.23 Additional hallucination benchmarks (E27; Table XXVI)

On the MME hallucination subsets (existence, count, position, colour; 240 questions) GROUND-X scores
92.5, identical to the backbone, with existence F1 100 for both; count, position and colour
questions are not bare existence claims, so under claim-parser v4.2.5 they never reach the claim
path and the model answers exactly as the backbone does. On HallusionBench (951 image questions)
GROUND-X reaches 65.2 ± 2.0 against the backbone's 66.4 (VD 48.5 vs 48.9, VS 66.5 vs 67.9), i.e.
no gain and a difference within seed noise; SPIN (66.6) and the backbone are the best of the
block, KG/Ontology-RAG the worst (51.9). Both are null results for the method: the POPE-style
existence pathway does not transfer to counting, spatial, colour or chart/illusion questions.

## 5.24 Representation-steering baselines under the shared protocol (E38; Tables III–V, XXI)

The reviewer asked for the closest internal-intervention methods on the same backbone. SHARP and
VLI have no public implementation; we therefore ran Activation Steering Decoding with its official
code (released as AOD, which supports Qwen2.5-VL-7B) and ported VTI's latent-space steering to the
backbone. Both are evaluated under the GROUND protocol, i.e. their steering directions are fitted on
the DEV presence questions / DEV COCO-train images, never on a benchmark's test set (the official
AOD recipe trains on an 80/20 split of each hallucination benchmark itself). With a DEV-trained
direction — whose consistency probe reaches 0.925 against a 0.923 majority rate, i.e. the
direction is weak — ASD/AOD lands below the backbone on all three POPE partitions
(85.2 / 83.9 / 85.3 F1), is level with it on CHAIR (33.8 / 16.9), AMBER (87.2) and reasoning, and
takes the best MMHal score of the block (4.1 vs GROUND-X 4.0). VTI matches the backbone on POPE
(87.3 / 86.4 / 86.5), worsens CHAIR (35.0 / 17.8) and reasoning (OK-VQA 64.8, GQA 58.3, MuSLR 58.2)
and is the best method on AMBER discriminative F1 (88.5 ± 0.6, ahead of MR-MKG 88.2 and GROUND-X
87.4). Against these two, GROUND-X leads on every POPE partition, on CHAIR, on strict OCR-in
(68.4 vs 46.0 / 36.2) and on reasoning preservation, and loses AMBER to VTI and MMHal to AOD by
0.1. The steering baselines' cost is also higher: AOD runs two full decoding streams.

## 5.25 Geometry visualisation and diagnostics (E46; Fig. fig_boxes, fig_poincare; `E46/E46_geometry_diagnostics_s0`)

Figures `fig_boxes` and `fig_poincare` are drawn from the deployed Stage-1 geometry (`geometry_v23_s0`). The box
panels show direct T-Box axioms in the two coordinates that the drawn family actually uses, with an exact
containment / disjointness check in all 128 coordinates next to each axiom. Two properties of the trained geometry
are worth stating because they bound what the visualisations can show:

- **The boxes are effectively low-dimensional.** With the offset threshold 0.4, a concept box is narrow in 9 of 128
  coordinates at the median (mean 14.7, p90 25); 7 coordinates are narrow for more than half of all concepts and 59 for
  more than 5%. In the remaining coordinates the boxes span the full range, so containment and disjointness are
  decided in a handful of coordinates. 95.5% of the 30,146 training ⊑ axioms are exactly satisfied (Table VIII).
- **The entailment cones are saturated.** After training the learned per-subtree curvatures lie in [0.026, 0.945]
  (median 0.41) and ‖u‖ averages 0.63, so the half-aperture ψ(u_D) = asin(K(1−c‖u‖²)/(√c‖u‖)) clamps to 90° for 94.5%
  of parent concepts (median 89.97°). The cone test Ξ(u_D,u_C) ≤ ψ(u_D) is therefore satisfied for 100% of training
  ⊑ axioms (0% at initialisation, where ψ has median 60.6°), but as a half-space test rather than a narrow cone.
  This is consistent with E08 (Table VIII): the cone-only variant fails the fidelity gate and removing the cones
  (single-space) leaves downstream numbers unchanged. The hyperbolic factor is retained in the deployed model for
  the hierarchy-distance features it provides to the router, not for the cone constraint. (Limitation 13.)

## 5.26 Latent-state visualisation (E45; Fig. fig_latent; `E45/E45_ground_gx23_latent_n400_s0`, `E45/E45_latent_metrics_s0`)

At the emitting position of 876 category mentions in teacher-forced gold captions on 400 DEV COCO images, the
backbone last-layer state h (3,584-d) and GROUND's projected box coordinate x = Π(h) (128-d) are embedded with PCA,
t-SNE and UMAP (balanced to ≤120 mentions per category; 398 points). Cluster quality is measured in the original
spaces, not in the 2-D embeddings:

| representation | silhouette (cosine, balanced) | 10-NN purity (balanced; chance 0.231) | silhouette (all) | 10-NN purity (all; chance 0.495) |
|---|---:|---:|---:|---:|
| backbone h | 0.149 | 0.756 | 0.275 | 0.831 |
| GROUND x = Π(h) | 0.132 | 0.738 | 0.276 | 0.815 |

The projection does **not** make the categories more separable than they already are in the backbone: `person` forms
its own cluster in both spaces and the four object categories overlap in both. This is the expected outcome of a
projection trained for box membership of the *mentioned concept* rather than for category clustering, and it is
reported as measured (R4).

## 5.27 POES hidden-state movement (E47; Fig. fig_poes; `E47/E47_ground_gx23_poes_movement_n200_s0`)

The deployed configuration uses η = 0 (identity). To show what the trained step does, the capture runs it at the
trained scale (η₀×1) on 865 category mentions in DEV captions. One step lowers the box energy of x against the
mentioned concept's box for 98.5% of mentions (mean 0.876 → 0.754) and raises the share of states inside that box
from 33.9% to 56.0%, while leaving the direction of h essentially unchanged (mean cos(h,h′) = 0.9990; 95% ≥ 0.9987)
with a relative step of 0.044 on average, bounded by the 0.05 trust-region cap (p95 = 0.050). This is the mechanism
the E10/E50 η sweep evaluates downstream; the sweep decides whether the deployed η stays 0.

## 5.28 Inference-time component grid (E50; Fig. fig_components, Table XXVII; cells under `E21/`)

Claim fusion × AGCA on POPE and S-CRD × AGCA on captions, evaluated on the same trained checkpoints (3 seeds; the
full model at 5):

| POPE-adv F1 | AGCA on (λ = 0.5) | AGCA off (λ = 0) |
|---|---:|---:|
| fusion on | 87.7 ± 2.3 (n=5) | 87.0 ± 2.7 (n=3) |
| fusion off | 85.7 ± 3.5 (n=3) | 85.8 ± 3.5 (n=3) |

| captions (CHAIR_s / OCR-in) | AGCA on | AGCA off |
|---|---|---|
| S-CRD on | 32.4 ± 2.6 / 43.7 ± 1.9 (n=5) | 31.3 ± 0.6 / 41.6 ± 1.4 (n=3) |
| S-CRD off | 33.9 ± 0.4 / 31.7 ± 1.5 (n=3) | 33.1 ± 1.0 / 30.5 ± 0.8 (n=3) |

Claim fusion carries the POPE effect (−2.0 F1 without it, with AGCA on or off), and S-CRD carries the OCR-in effect
(−12.0 / −11.1 points without it). AGCA's own effect is within noise in every row: +0.7 F1 on POPE with fusion on and
−0.1 with fusion off; on captions it costs 1.1 CHAIR_s and gains 2.1 OCR-in with S-CRD on, and 0.8 CHAIR_s / 1.2
OCR-in with S-CRD off. There is no interaction between the components. Backbone reference: POPE-adv F1 85.6,
CHAIR_s 33.4, OCR-in 30.9, so the "all off" cells sit at the backbone (85.8; 33.1 / 30.5), as they should.

**POES scale (η DEV sweep, Table XXVII, fig_sweeps).** On the deployed checkpoints (seeds 0–2) GQA-dev accuracy is
flat in η (76.1 ± 1.4 at η = 0; 76.3 / 75.9 / 75.9 / 76.1 at η = 0.25 / 0.5 / 1 / 2) and presence-dev F1 rises by at
most 0.7 points (93.1 at η = 0, one seed; 93.3 / 93.4 / 93.5 / 93.8 at 3 seeds, sd ≤ 0.4). Together with the
test-side POES-on cells of Table VII (POPE-adv F1 88.0 vs 87.7, CHAIR_s 34.3 vs 32.4) and the per-token cost of the
full OMP path (§5.32), the deployed η = 0 is kept (ADR-007). The E47 capture shows what the step does when enabled.

## 5.29 Router confusion by category (E52; Fig. fig_confusion; `E37/E37_ground_gx23_grounding_audit_n500_s0`, `E52/E52_router_confusion_s0`)

Audit v4 scores the router at the emitting position q−1 on 20,074 mention tokens in 500 DEV captions: exact-concept
top-1 50.8%, top-5 76.8%, top-8 (the deployed k) 81.2%; on first tokens of a mention 53.3% / 84.5% (top-1 / top-8).
Collapsing concepts to coarse T-Box categories exposes a **person attractor**: 36% of animal and 36% of vehicle
mentions, 29% of furniture and 24% of clothing / container mentions are routed top-1 to a *person*-category concept,
while person mentions themselves are routed within their category 71% of the time. Within-category routing is
weakest for `device` (34%; 41% to `other`) and `furniture` (37%), strongest for `structure` (61%), `food` (67%) and
`person` (71%). Top-8 exact accuracy is 65–92% across categories (furniture 65%, device 68%, body part 92%). The
person attractor is consistent with the instruction mixture (598 of 876 category mentions in E45 are `person`) and
is the most direct lever on the router's weak top-1 (Limitation 9 / E37).

## 5.30 AGCA attention maps (E48; Fig. fig_attention, fig_attention_stats; `E48/E48_ground_gx23_attention_s0`, `E48/E48_attention_stats_s0`)

Head-averaged attention from the emitting position of a probe-concept mention to the visual tokens at the AGCA
layers (25, 26), with the ontology bias off (λ = 0) and at the deployed λ = 0.5, on 24 DEV images (54 mention × layer
pairs; eager attention, teacher-forced captions). The bias is dense (84% of visual cells have |b| > 0.1, mean |b|
0.33, mean per-map maximum 3.3) but **its effect on the attention rows is small**: the mean L1 change of the visual
attention row is 0.059 (rows sum to ≤ 1; max 0.17), the largest single-cell change averages 0.005, and the attention
mass on the mentioned concept's ABox boxes moves from 0.112 to 0.109 (Δ = −0.003 over the 18 pairs that have an
entity). The maps therefore look identical with and without the bias, which is the mechanistic counterpart of the
E10 λ sweep (flat) and the E50 grid (AGCA off costs 0.7 POPE-adv F1 and 2.1 OCR-in points). AGCA's measurable
contribution is small and is reported as such.

## 5.31 Decoder probability shift under S-CRD (E49; Fig. fig_scrd; `E49/E49_ground_gx23c_scrd_trace_n60_s0`, `E49/E49_scrd_contested_stats_s0`; METHODOLOGY v4.2.6)

G06 (2026-10-03): the runtime conflict score was found to be a sum over hierarchy-lifted disjoint labels rather
than the bounded maximum of Eq. (7); it was corrected (METHODOLOGY 4.2.6, ADR-008) and this analysis was re-run on
the corrected runtime. The legacy trace is kept under `E49/_superseded_conflict_sum_v425/` and must not be quoted.

With config B on 60 DEV captions the span penalty is applied 77,695 times (every braked vocabulary token at every
step); 14,892 applications hit tokens that were in contention (p_before ≥ 0.05), and the penalty lowers their
probability by 0.099 on average (median 0.072). Every raw conflict score lies in [0, 1] (max 0.99997; 0 of 77,695
out of range), the weighted term equals γ_O × raw for every record and the total penalty equals the visual term
plus the weighted conflict term (|Δ| ≤ 10⁻⁶). Of the 293 contested tokens whose concept maps to a COCO category,
**66 (23%) name an object absent from the gold annotation and 227 (77%) name an object that is present**. The
largest drops among absent objects come from conflicts such as orange ⊓ art, heron ⊓ flower, vase ⊓ television
on the same entity (raw conflict 0.66–1.00, γ_O = 1). With the bounded conflict the penalty on hallucinated
tokens is weaker than under the legacy sum (mean drop 0.10 vs 0.20) and its precision on contested tokens is
lower (23% vs 31%); the effect of this on CHAIR / OCR-in is measured by the E54 re-evaluation (§5.34).

## 5.32 FLOPs and their attribution (E43b; `reports/complexity_table.md`; `E43/E43_flops_n10_s0`, `E43_flops_nocrd_n10_s0`, `E43_flops_nocrd_noomp_n10_s0`)

Operator-level FLOP counts (torch `FlopCounterMode`, eager attention, batch 1, the E11 COCO probe, 64 new tokens):
the backbone costs 7,073 GFLOPs for prefill and 15.0 GFLOPs per decoded token; GROUND-X (config A) costs 7,796
(+10.2%) and 28.6 (+90.6%). Disabling CRD changes nothing (28.6); disabling CRD and OMP together returns to the
backbone's per-token cost (14.4 GFLOPs) and leaves +8.8% on prefill (the ABox / region router and AGCA
signatures). **All per-token overhead is therefore the OMP path (concept router + lexical lens at every step)**,
which is the same component E11 attributes the wall-clock overhead to (37.9 vs 25.1 ms per token, +51%; the
pre-4.2.3 path was 120 ms). The FLOP overhead (+91%) is larger than the latency overhead (+51%) because the router
and lens are dense matrix products that run at high utilisation. This is the cost that a cheaper router (e.g.
scoring only the top-k signature block, or every second token) would reduce; it is reported as measured.

## 5.33 Geometry dimension sensitivity (E51; Fig. fig_dims, Table XXVIII; `geometry_v23_d{64,256}_s0`, E51 cells)

Stage 1 retrained at d_E = d_H ∈ {64, 256} on the v23c T-Box with the deployed recipe (100k steps, seed 0) reaches
the fidelity gate in every case: 95.6% (d=64), 95.4% (d=128, deployed), 95.9% (d=256) after noise pruning, with
the same per-family profile (⊑ 95.5 / 95.5 / 95.6, ⊥ 100 / 100 / 100, roles 94.7 / 93.5 / 95.2). Stage-1 fidelity
is therefore flat in the dimension, consistent with §5.25 (the boxes use ~9 active coordinates regardless of d).
Downstream cells (CCR, POPE-adv F1, CHAIR_s / OCR-in after Stage 2 at each d) are queued behind the Stage-2
trainings `S2d64` / `S2d256` and are filled in Table XXVIII when they land.

## 5.34 Corrected-runtime re-evaluation (E54; METHODOLOGY v4.2.6; Table XXX)

The G06 correction (conflict = bounded Eq. 7 maximum) changes generation under config B and, where every entity
carries disjoint mass, the claim score under config A. On DEV it flips 3 of 600 presence-dev answers (F1 93.1 →
93.3); the claim-fusion re-fit under the corrected feature gives the same DEV accuracy at λ_c = 1 (94.33%), so
the fusion coefficients are retained. Because the raw conflict is now ≤ 1, the DEV-selected S-CRD weight γ_O = 1
no longer produces the consistency effect (captions DEV OCR-in 32.5 vs 40.8); γ_O was re-selected on DEV
(γ_O = 8: OCR-in 48.5, OVC 0.88, CHAIR_s 31.8; ADR-008) before any test cell was run. All GROUND-X headline cells
that consume the conflict were recomputed on the corrected runtime at both weights (5 seeds each):

| configuration | POPE-adv F1 | POPE acc | CHAIR_s | CHAIR_i | OCR-in (strict) | OVC (strict) | AMBER-d F1 | AMBER-g CHAIR | MMHal | CCR_assert |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy summed conflict (v4.2.5, all earlier tables) | 87.7 ± 2.3 | 89.1 ± 0.6 | 32.4 ± 2.6 | 16.6 ± 1.1 | 68.4 ± 1.8 | 0.43 | 87.4 ± 0.7 | 6.9 ± 0.8 | 4.0 ± 0.1 | 1.9 ± 0.6 |
| Eq. 7, γ_O = 1 | 88.0 ± 2.4 | 89.3 ± 0.5 | 33.7 ± 2.0 | 16.6 ± 0.9 | 60.8 ± 1.0 | 0.56 | 87.6 ± 0.5 | 5.2 ± 0.4 | 3.9 ± 0.0 | 1.9 ± 0.6 |
| **Eq. 7, γ_O = 8 (deployed v4.2.6)** | 88.0 ± 2.4 | 89.3 ± 0.5 | 32.8 ± 1.7 | 17.8 ± 0.9 | 70.2 ± 2.2 | 0.45 | 87.6 ± 0.5 | 9.2 ± 2.1 | 3.9 ± 0.1 | 1.9 ± 0.6 |

The yes/no path is unchanged within noise (4 of 1000 POPE answers per seed). At γ_O = 8 the ontology-consistency
effect is recovered and slightly exceeds the legacy run (OCR-in 70.2 vs 68.4; OVC 0.45 vs 0.43; CHAIR_s 32.8 vs
32.4), while CHAIR_i rises by 1.2 points and AMBER-g CHAIR worsens (9.2 vs 6.9; coverage 54.9 vs 58.0), and MMHal
drops by 0.1. These cells replace the GROUND-X rows of Tables I, IV, V and VI in the manuscript; the inference-time
caption ablations (Table XXVII) and the caption qualitative panel were produced under the summed runtime and are
labelled as such until re-run.

## 5.35 Same-entity existence claim (G07 / E55; METHODOLOGY v4.2.7; Table XXX row 4)

Figure 7 had shown the conflict of asserting the queried concept on a *different* entity (car ⊓ tree on a tree
entity) as the claim's conflict. Tracing the deployed claim rule (v4.1.7 "image" mode, s = ê(C) − λ_c·min_k
conflict(C, e_k)) showed that this was not only a display problem: ê could come from the spatially unbound pooled
cells (842 of 961 POPE claims have no ABox entity for the queried concept) and the subtracted conflict was the
minimum over all entities, so every firing of the term combined evidence and conflict from different entities
(20 of 961 POPE claims; 31 of 600 presence-dev questions). The paper's Eq. (14) — s∃(C) = max_k [q(C|e_k) −
λ_c conflict_t(C,e_k)], empty-entity case 0 — is same-entity by construction and is now the deployed rule
(`claim_mode=entity_strict`, ADR-009, selected on DEV with a pre-registered 0.5 pp margin: fused DEV accuracy 94.0%
vs 94.5% for the image rule; the fusion coefficients were refitted on DEV at λ_c = 1). The implementation records
the witness entity, its evidence, its conflict and the (unused) conflicts of all other entities; 961/961 E24 rows
satisfy "conflict entity = evidence entity", with 0 cross-entity uses (`reports/G06_record_audit.json`).

Test cells under the same-entity rule (`ground_gx23s`, 5 seeds; config-B cells unchanged from §5.34):

| rule | POPE-rand F1 | POPE-pop F1 | POPE-adv F1 | POPE acc | MME-hal acc (3) | HallusionBench acc (3) | AMBER-d F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| backbone Qwen2.5-VL-7B | 87.0 ± 1.4 | 85.8 ± 1.5 | 86.3 ± 2.8 | 87.6 ± 0.8 | 92.5 | 66.4 | 87.4 ± 0.5 |
| image rule, legacy conflict (v4.2.5) | 89.4 ± 1.7 | 88.2 ± 1.1 | 87.7 ± 2.3 | 89.1 ± 0.6 | 92.5 | 65.2 ± 2.0 | 87.4 ± 0.7 |
| image rule, Eq. 7 conflict (v4.2.6) | 89.6 ± 1.8 | 88.3 ± 1.1 | 88.0 ± 2.4 | 89.3 ± 0.5 | — | — | 87.6 ± 0.5 |
| **Eq. 14 same-entity (v4.2.7)** | 91.1 ± 1.5 | 89.5 ± 1.3 | 88.3 ± 2.2 | 90.0 ± 0.7 | 92.5 | 66.3 ± 0.1 | 87.1 ± 0.6 |

The same-entity rule improves every POPE partition over the previous rule (+1.5 / +1.2 / +0.3 F1, +0.7 accuracy)
and restores HallusionBench to the backbone level, while AMBER-d F1 moves from 87.6 to 87.1 (backbone 87.4; within
one seed std); the seed-0 E24 diagnostic now corrects 48 backbone answers and breaks 15 (image rule: 32 / 6). MME-hal
is identical for every configuration (92.5). These `ground_gx23s` cells are the deployed v4.2.7 values for the
manuscript's POPE, AMBER-d, MME and HallusionBench rows.

## 5.36 Claim-fusion ablation isolated (G08 / E56; Table XXXI)

The "w/o claim fusion" row of the manuscript's Table 6 was read as changing CHAIR_s from 24.4 to 32.7. The ablation
is inference-only (same checkpoints, same frozen environment, only the fusion coefficients removed) and the claim
branch attaches only to bare existence questions: 0 activations on 50 caption prompts, 50 / 50 on presence-dev
questions, 1 / 50 on GQA-dev (`G08/claim_branch_activation_gx23s`). The captions of the full model and of the ablation
are byte-identical in every seed (0 of 500 differ), so the CHAIR cell of that row is "= full"; the printed 24.4 was a
stale full-model cell (chair_audit/). Under the deployed v4.2.7 configuration (`ground_gx23s` vs
`ground_gx23s_nofusion`, matched seeds 0–2): POPE accuracy 89.9 → 87.5 (−2.4), POPE-adv F1 87.7 → 85.7 (−2.0),
AMBER-d F1 86.7 → 87.2 (+0.5), CHAIR_s / GQA / MMMU unchanged (identical outputs). The LM-only path is byte-identical
across the legacy and current environments (0 / 1000 POPE answers differ), so the row isolates exactly the branch.

## 5.37 Verification and coverage diagnostics (E57; `E57/E57_verification_coverage_s0`; v4.2.7, 5 seeds × 200 captions)

Nonempty extraction C_ext = 100.0 ± 0.0 (every response carries ≥ 1 completed assertion; 3,972–4,209 per seed),
assertion linking C_link = 100.0 ± 0.0 (every completed assertion carries a mention scope in the implementation, so
eligibility is not a filter), response eligibility C_elig = 100.0 ± 0.0, local pass P_local = 1.9 ± 0.6 (44–109
assertions per seed), eligible joint pass P_joint|elig = 0.0 ± 0.0 and all-response joint pass P_joint,all =
0.0 ± 0.0: no response has all of its assertions locally certified, so the joint certificate never fires; in addition
24–45 responses per seed contain a per-scope assertion set that is not jointly satisfiable under the T-Box. Coverage
is not the bottleneck of the certificate; the local check is (§5.21, Limitation 10).
