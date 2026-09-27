# Results, Discussion, Limitations — draft against the final numbers (Tables III–V)

All numbers below are copied from `reports/manuscript_tables.txt` (rendered from results JSON;
R1) and `reports/analysis_gx23/` (statistics). Five seeds per cell; every compared method runs
on Qwen2.5-VL-7B on the same benchmark files under the same frozen harness (ADR-006).

## 5.1 Hallucination (Table III)

GROUND-X is the strongest method in the matched block on four of seven columns. On POPE it
reaches F1 89.4 / 88.2 / 87.7 (random / popular / adversarial); the popular split is a clear
lead (+1.1 over MR-MKG, +2.4 over the backbone) and the adversarial split ties VCD (87.7 vs
87.6). Pooled POPE accuracy, 89.12 ± 0.55, exceeds every baseline with example-level paired
bootstrap 95% CIs excluding zero (backbone +1.54 [+1.06, +2.06]; VCD +0.66 [+0.12, +1.20];
OPERA +1.16; SPIN +1.58; MR-MKG +0.72; KG/Ontology-RAG +1.70), all significant after
Holm–Bonferroni. On AMBER (discriminative) GROUND-X reaches F1 88.9 ± 0.5 (existence F1 96.2,
precision 100 on four of five seeds), +0.7 over MR-MKG and +1.5 over the backbone; on MMHal it
scores 4.0 ± 0.1, the best in the block.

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
loses 1.6 pp POPE accuracy (CI [1.1, 2.1]), 1.6 AMBER F1 and 0.9 CHAIR_s, and certifies
nothing: the T-Box logic is load-bearing where it acts. The random-geometry control (boxes and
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
p < 10⁻⁴, Cohen's d = 1.77. AMBER discriminative F1 moves the same way (87.3 ± 0.4 vs
88.9 ± 0.5), and the certificate collapses: 0.0% of assertions certify under the shuffled
T-Box against 1.9% under the real one, because no emitted concept sits in a box that is
consistent with its permuted axioms. GQA (60.2 vs 60.1, CI [−0.4, +0.1]) and MMMU (52.7 vs
53.0, CI [−0.1, +0.4]) are unchanged, so the hierarchy is load-bearing exactly where it acts
(existence claims and their certification) and nowhere else.

The random-geometry control separates the two things the ontology contributes. It destroys
the compiled geometry at load time on the *real* checkpoint (boxes and cones re-randomised;
the symbolic T-Box, the lexical lens and the fitted fusion untouched). On POPE its predictions
are identical to the full model's on every question (5 seeds, 5,000 questions, 0 differing;
accuracy 89.1 vs 89.1), AMBER F1 is 88.8 vs 88.9 (5 seeds), and certification again collapses to 0.0%.
So the existence-QA margin over the shuffled control is carried entirely by the symbolic
path — lexical evidence lens, T-Box logic in the ABox, claim fusion — and the compiled
geometry is what the certificate, and only the certificate, needs. We state this plainly:
the mixed-curvature geometry is the certification substrate, not the source of the
hallucination gains, which is also why the two geometry-reading steering modules (POES, AGCA)
are inert on these benchmarks.

*Ablations.* Removing the fused claim rule drops POPE accuracy from 89.1 to 87.5 and
adversarial F1 from 87.7 to 85.7 (three seeds), and AMBER F1 from 88.9 to 87.2 — the whole
POPE/AMBER margin over the shuffled control is the claim path. Switching pullback steering on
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
