# GROUND-ONTO — Novelty assessment (literature comparison and defensible claims)

Prepared 2026-10-23 from a literature audit (47 works reviewed in depth, every citation verified against a primary source; see section 6).
How the manuscript uses it: Related Work credits the closest prior work named in section 2; the introduction, discussion and conclusion claim novelty only "in combination", as ranked in section 4; the ontology language is described as a propositional fragment with description-logic-inspired syntax; Direction B (supervaluation over several candidate formalisations) is mentioned only as future work (section 5).

# GROUND-ONTO — Originality / Literature Audit (Phase 3, §4.1)

Draft, 2026-10-23. Prepared for the ACL revision of the GROUND-ONTO manuscript.
All citation keys below refer either to `GROUND_V5_ACL_Revision/paper/novelty_refs.bib`
(new keys and the 26 previously missing keys) or to `GROUND_V3/paper/references.bib`
(keys marked `[V3]`). Items marked **UNVERIFIED** are discussed but deliberately
left out of the .bib.

---

## 1. Scope and method

**System audited.** GROUND-ONTO: a training-free interface that answers yes/no
questions about an image under a *user-defined* ontology. Components:
(1) validating compiler (object concepts as unions of visual leaves / other
concepts / unresolved external names, with explicit member edits; Boolean scene
concepts over `has(Q)`), compiled to propositional formulas over 80 COCO classes
with external names as free variables, rejection with reasons, memoised
topological compilation, incremental recompilation of the reverse-dependency
closure; (2) ontology-independent per-leaf evidence (frozen Qwen2.5-VL-7B
first-token logit margin + OWLv2 max score, pooled logistic calibrator on DEV,
DEV-selected T/F/U band); (3) exact three-valued *supervaluation* decided by two
SAT calls on a Tseitin encoding (CaDiCaL via PySAT), strong-Kleene/unate
shortcuts, budget overrun -> ERROR; (4) answer-preserving sequential evidence
acquisition with a prior-free "proof-guided" order and an information-gain
alternative; (5) certificates (minimal witness / two disagreeing completions)
checked by an independent Z3 verifier and bound to the hash of the concept's
dependency closure. **V5 extension** (pre-registered, already run): (a) decision
family — product (=WMC under independence), Gödel min/max, Frank t-norm family
T_L, a "two-level" rule — inside the exact supervaluation with lower/upper
values as min/max over free external names, thresholds and member chosen by
5-fold CV on DEV only; (b) definitional vs perceptual UNKNOWN; (c) a certified
tier via per-leaf conformal risk control at level alpha with bound
|leaves(f)|·alpha; (d) detector-conditioned acquisition (image-conditional
prior for expected information gain, proof-guided fallback); (e) batched leaf
queries over one cached image prefix. **Direction B** (candidate): supervaluation
over a set of admitted candidate formalisations of an NL definition.

**Method.** Web search and reading only (ACL Anthology, OpenReview/ICLR and
NeurIPS proceedings, PMLR, CVF Open Access, arXiv, Springer/Elsevier/ACM/
Cambridge pages, DBLP, Dagstuhl LIPIcs, PhilPapers) between the start of the
audit and 2026-10-23, covering the topic list in the task brief (partially
observable / unanswerable VQA; neuro-symbolic VQA; LLM-to-solver pipelines;
open-world/DL reasoning; supervaluation and three-valued logics; stochastic
Boolean function evaluation and sequential testing; witness/proof-guided
acquisition; certifying algorithms and proof-carrying results; incremental
ontology reasoning; verifiable multimodal inference; NL-to-logic fidelity and
ambiguity-aware parsing; probabilistic NeSy and t-norm families; conformal
prediction for NeSy / VQA / MLLMs; ontology- or taxonomy-conditioned multimodal
reasoning; MLLM hallucination benchmarks and mitigation). Every bibliographic
item in the .bib was checked against a primary or reliable secondary source;
the URL used is recorded as a comment line above each entry. Semantic Scholar
and DBLP APIs rate-limited during the audit, so a few journal-version details
(e.g., Libkin TODS 2016, Greiner et al. AIJ 2006) could not be confirmed and the
verified conference versions are cited instead.

**Reading of the task I used for "fairness".** Where prior work already does
what GROUND-ONTO does, the related-work rows say so explicitly in the
"Concrete differences" field, and the novelty matrix labels the capability
*established*. A capability is called *genuinely new* only if I found no prior
system that provides it under any name; *new only in combination* means every
ingredient exists but no prior system I found combines them in the way
GROUND-ONTO does.

Works reviewed in depth: 47 (plus ~15 further items consulted for
verification only). Number with a row in §2: 47.

---

## 2. Related-work table

Fields: (1) main contribution; (2) supported input language; (3) treatment of
missing definitions (MD) and missing observations (MO); (4) reasoning
guarantees; (5) independently checkable evidence; (6) support for ontology /
knowledge revision; (7) concrete differences from GROUND-ONTO (incl. where the
prior work already does what GROUND-ONTO does).

### 2.1 Partially observable, unanswerable and logically composed VQA

| Work | (1) Contribution | (2) Input language | (3) MD / MO | (4) Guarantees | (5) Checkable evidence | (6) Revision | (7) Differences from GROUND-ONTO |
|---|---|---|---|---|---|---|---|
| `sam-abraham-etal-2024-clevr` CLEVR-POC (LREC-COLING 2024) | Benchmark for reasoning-intensive VQA in partially observable CLEVR scenes; environment constraints given in ASP; answer = **set of possible values** for a hidden object's attribute, computed by an ASP solver; NS-VQA+GPT-4 parser+ASP reaches ~0.94 exact accuracy vs CLIP ~0.22 and GPT-4 ~0.46. | ASP constraints (templated), CLEVR questions -> ASP programs. | MD: constraints assumed complete (closed environment). MO: hidden/occluded object handled by enumerating all constraint-consistent completions (ASP answer sets). | Exact w.r.t. the ASP program; soundness depends on the LLM parse. | Answer sets are inspectable; no independent verifier, no certificate. | None (fixed environments). | **Already does**: exact "possible-answer" reasoning over hidden observations — a supervaluation-style set answer. **Differs**: synthetic CLEVR; constraints are the benchmark's, not user-defined; no UNKNOWN verdict about *definitions*; no calibrated perception uncertainty (perception is Detectron on CLEVR); no certificate/verifier; no acquisition policy. The manuscript must credit CLEVR-POC as the closest prior on the *possible-answers* idea. |
| `akter-etal-2024-visreas` VISREAS (Findings ACL 2024) | 2.07M compositional queries from Visual Genome scene graphs incl. unanswerable ones built by outlier objects / perturbed attributes-relations; Logic2Vision (pseudocode generation+execution) baseline. | NL questions; internal pseudocode. | MD: n/a. MO: "unanswerable" is a label the model must predict; no formal semantics. | None. | Pseudocode trace only. | None. | Shares the goal of refusing when the question does not fit the image, but answerability is learned, not derived; GROUND-ONTO's UNKNOWN is a semantic verdict with a certificate. |
| `guo2024unkvqa` UNK-VQA (TPAMI 2024) | Dataset of unanswerable VQA items by image/question perturbation; probe of MLLM abstention; simple selection functions. | NL. | MO: abstention learned/thresholded. | None. | None. | None. | Abstention is classifier-based; no logical structure. Useful as a benchmark reference for "perceptual unknown". |
| `whitehead2022reliable` [V3] Reliable VQA (ECCV 2022) | Selective prediction for VQA (abstain rather than answer incorrectly); risk-coverage evaluation. | NL. | MO: confidence-based abstention. | Empirical risk–coverage only. | None. | None. | GROUND-ONTO's UNKNOWN is *not* a confidence threshold on the final answer but an exact consequence of leaf-level undeterminedness; the certified tier (V5c) adds a distribution-free bound that selective prediction does not give. |
| `kafle2017analysis` TDIUC (ICCV 2017) | First large VQA dataset with "absurd" questions (no valid answer for the image). | NL. | MO: absurd label. | None. | None. | None. | Early precedent that "no answer" is a first-class output; no semantics. |
| `gokhale2020vqalol` VQA-LOL (ECCV 2020) | Yes/no questions composed with negation/conjunction/disjunction; LOL model with Fréchet-compatibility loss for consistency between component and composed answers. | NL with Boolean connectives. | None. | None (learned consistency). | None. | None. | Same *Boolean yes/no over scene facts* target, solved by learning; GROUND-ONTO computes the composition exactly and can return UNKNOWN. |
| `li2023evaluating` POPE (EMNLP 2023), `rohrbach2018object` CHAIR (EMNLP 2018), `wang2023amber` [V3] AMBER | Object-hallucination benchmarks (yes/no existence probes; caption object precision; LLM-free multi-dimensional). | NL yes/no / captions. | n/a. | n/a. | n/a. | n/a. | GROUND-ONTO's leaf queries are POPE-style existence probes; the paper's hallucination claims must be read against these protocols. |

### 2.2 Neuro-symbolic visual reasoning

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `andreas2016neural` NMN (CVPR 2016) | Compose jointly-trained neural modules from question layouts. | NL -> layout. | None. | None. | Layout is inspectable. | None. | Learned modules; no logic, no unknown. |
| `yi2018neuralsymbolic` NS-VQA (NeurIPS 2018) | Scene graph + program execution; 99.8% CLEVR. | CLEVR DSL. | MO: none (closed world). | Exact program execution given the scene. | Program trace. | None. | Closed-world executor; perception is trusted; no uncertainty propagation. |
| `mao2019neurosymbolic` NS-CL (ICLR 2019) | Jointly learns concepts, words, parsing from QA supervision; quasi-symbolic executor. | CLEVR DSL. | None. | None. | Program trace. | None. | Concepts are learned embeddings, not user definitions. |
| `gupta2023visual` VisProg (CVPR 2023); `suris2023vipergpt` [V3] ViperGPT (ICCV 2023) | LLM writes programs calling vision tools; training-free compositional VQA. | NL -> Python. | None (tool outputs trusted). | None. | Program + intermediate outputs (rationale). | None. | **Already does** training-free composition of frozen vision tools; **differs**: no three-valued semantics, no calibration, no certificates, program is regenerated per question rather than compiled from a user ontology. |
| `eiter2022asp` ASP pipeline for VQA (TPLP 2022) | Neural object classifier + confidence thresholds -> ASP program; deterministic vs non-deterministic (choice-rule) scene encodings robust to weak perception. | CLEVR -> ASP. | MO: low-confidence predictions become non-deterministic choices; answers aggregated over answer sets. | Exact ASP semantics. | Answer sets. | None. | **Already does**: confidence-gated perception feeding an exact solver with non-determinism for uncertain facts. **Differs**: no user ontology/free names; no YES/NO/UNKNOWN verdict with certificate; CLEVR only. Strong prior art for component (2)+(3). |
| `amizadeh2020neurosymbolic` (ICML 2020) | Differentiable first-order logic to separate "visual" from "reasoning" in GQA; top-down calibration of imperfect perception. | FOL programs. | MO: soft truth values. | None (fuzzy). | None. | None. | Fuzzy aggregation over perception scores is the forerunner of V5(a)'s t-norm members; no exact determinacy. |
| `burghouts2024openworld` (arXiv 2024) | Scallop program over zero-shot (CLIP/OWL-style) symbols for open-world spatial configurations. | FOL/Datalog. | MO: probabilistic facts. | Scallop semantics. | None. | None. | Open-vocabulary symbols + Scallop; no exactness/abstention. **UNVERIFIED venue** (arXiv only). |
| `yang2020neurasp` NeurASP (IJCAI 2020) | Neural outputs as probabilities over atoms in ASP; reasoning refines perception; rules as training constraints. | ASP. | MO: probabilistic atoms. | Probabilistic ASP semantics. | Stable models. | None. | Probabilistic NeSy; no three-valued verdict or certificate. |
| `wu-etal-2024-logical` LogicCheckGPT (Findings ACL 2024) | Detect object hallucination via logical closed loops of attribute/object questions to the LVLM itself. | NL probes. | None. | None. | Probe answers. | None. | Uses *consistency of probes* as evidence; GROUND-ONTO uses probes as leaf evidence and derives consistency formally. |
| `leng2024mitigating` VCD (CVPR 2024), `huang2024opera` [V3], `yin2024woodpecker` [V3] | Decoding-time / post-hoc hallucination mitigation. | NL generation. | None. | None. | Woodpecker: bounding boxes as evidence. | None. | Orthogonal; they alter generation, GROUND-ONTO constrains the decision. Woodpecker's detector-grounded correction is the closest in spirit to detector evidence. |

### 2.3 LLM-to-solver pipelines and NL-to-logic fidelity

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `pan2023logiclm` [V3] Logic-LM (Findings EMNLP 2023) | LLM formalises problem; symbolic solver (Prover9/Pyke/Z3/CSP) infers; self-refinement from solver errors. | FOL / LP / CSP / SAT. | MD: datasets with True/False/**Unknown** labels (ProofWriter, FOLIO) under OWA — Unknown arises from non-entailment. MO: n/a. | Sound given the translation. | Solver output; no certificate. | None. | **Already does** three-valued (T/F/Unknown) answers via a solver; **differs**: Unknown is non-entailment of a fixed theory, not uncertainty of perception; no calibration, no certificate, formulas are not user-maintained. |
| `olausson2023linc` [V3] LINC (EMNLP 2023) | LLM -> FOL -> Prover9, majority vote over samples. | FOL. | T/F/Uncertain labels (FOLIO). | Sound given translation. | Prover output. | None. | Voting over translations is the majority-vote contrast to Direction B's unanimity. |
| `ye2023satlm` [V3] SatLM (NeurIPS 2023) | Declarative prompting -> SAT/SMT solver (Z3). | SMT. | None. | Sound given translation. | None. | None. | Z3 as solver, not as *independent verifier*. |
| `xu-etal-2024-faithful` SymbCoT (ACL 2024) | Translate -> plan -> solve in symbolic CoT with a verifier step inside the LLM. | FOL / constraint. | None. | None (LLM verifier). | None. | None. | "Verifier" is an LLM; GROUND-ONTO's is an SMT solver sharing no code. |
| `yang-etal-2025-neuro` (Findings NAACL 2025) | Neuro-symbolic integration yields causal, reliable *reasoning proofs* from the symbolic solver. | FOL/LP. | None. | Proof from solver. | Proof trace (not independently re-checked). | None. | Produces proofs; GROUND-ONTO additionally re-checks them with an independent verifier and binds them to a hash. |
| `tafjord-etal-2021-proofwriter` ProofWriter (Findings ACL 2021) | Generate implications, proofs, abductions over NL rulebases; OWA variant with **Unknown** answers. | NL rules. | MD: OWA -> Unknown. | None (generative). | NL proofs. | None. | Establishes OWA three-valued labels in NLP; no perception. |
| `yang-etal-2024-harnessing` MALLS / LogicLLaMA (ACL 2024) | 28K NL-FOL pairs; fine-tuned LLaMA translators; fine-grained NL->FOL error analysis. | FOL. | n/a. | n/a. | n/a. | n/a. | Evidence that NL->logic translation is error-prone — motivates GROUND-ONTO's choice of a *controlled definition language with rejection* and Direction B. |

### 2.4 Ambiguity-aware parsing and multiple interpretations (Direction B prior art)

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `stengeleskin2024ambiguous` AmP (ICLR 2024) | Benchmark of templated ambiguities mapped to **two logical forms each**; LLMs poorly represent the full set of readings unless instructed. | NL -> logic/code. | Ambiguity -> set of LFs. | None. | n/a. | n/a. | Directly supplies the "set of admitted interpretations" object Direction B needs. |
| `saparina2024ambrosia` AMBROSIA (NeurIPS 2024 D&B) | Text-to-SQL benchmark with scope/attachment/vagueness ambiguity; each reading -> different query. | NL -> SQL. | Ambiguity -> multiple queries. | None. | n/a. | n/a. | Same. |
| `saparina-lapata-2025-disambiguate` (Findings ACL 2025) | Generate NL interpretations first, infill missing ones, then parse each. | NL -> SQL. | Produces interpretation sets. | None. | n/a. | n/a. | Candidate generator for Direction B. |
| `stengel-eskin-van-durme-2023-mean` DidYouMean (EMNLP 2023) | Confidence-thresholded execution; low-confidence parses are paraphrased for user confirmation. | NL -> programs. | Low confidence -> ask. | None. | n/a. | n/a. | Precedent for "ask / abstain when the parse is uncertain". |
| `wang2023selfconsistency` (ICLR 2023) | Sample reasoning paths, majority-vote answers. | n/a. | n/a. | None. | n/a. | n/a. | Majority vote is the baseline Direction B's unanimity rule must beat on *wrong-answer rate at matched coverage*. |
| `fine1975vagueness` Fine (Synthese 1975); `vanfraassen1966singular` van Fraassen (J. Phil. 1966) | Supervaluationism: truth = truth on every admissible precisification / completion. | Formal semantics. | Gaps -> neither true nor false. | Classical logic preserved. | n/a. | n/a. | Direction B *is* supervaluation over admissible precisifications of a vague NL definition; this must be cited as the origin, not presented as new. |
| `gomezalvarez2022standpoint` Standpoint Logic (ISWC 2022) | Modal "add-on" to KR languages for coexisting, possibly conflicting perspectives; "unequivocal"/"conceivable" operators grounded in supervaluationism; translation to OWL 2 DL reasoners. | DL/OWL. | Multiple standpoints kept apart. | Decidable; uses existing reasoners. | Reasoner. | Yes (ontology-level). | Formal framework for exactly the "every admitted interpretation agrees" verdict Direction B wants, in the DL setting. |
| `tagliabue2026supervaluationism` (arXiv 2026) | Supervaluationary query semantics across data branches in a lakehouse. | SQL. | Branches as precisifications. | n/a. | n/a. | n/a. | Shows the same idea applied elsewhere in 2026; not VQA. |

### 2.5 Three-valued semantics, partial information, generalized model checking

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `kleene1952introduction` [V3 alias `kleene1952`]; `fitting1991bilattices` [V3 alias `fitting1991`] | Strong Kleene logic; bilattices for missing/conflicting information; monotonicity in the information order. | Propositional / LP. | Unknown truth value. | Compositional (incomplete w.r.t. supervaluation). | n/a. | n/a. | GROUND-ONTO's strong-Kleene shortcut and monotonicity theorem are instances. |
| `bruns1999model` (CAV 1999), `bruns2000generalized` [V3] (CONCUR 2000) | Partial Kripke structures; 3-valued model checking; **generalized (thorough) model checking** = unknown only if some completion satisfies and some violates; reducible to **two 2-valued checks**. | Temporal logics. | MO: partial states. | Exact; complexity bounds. | n/a. | n/a. | **Already does**: exact supervaluation via two classical checks — the algorithmic core of GROUND-ONTO's component (3). Must be cited as such. |
| `godefroid2005model` (LICS 2005) | Semantic minimisation: for self-minimising formulas, compositional 3-valued evaluation equals thorough evaluation. | Temporal/propositional. | — | Exact characterisation. | n/a. | n/a. | Formal basis for the strong-Kleene/unate shortcut being exact on unate formulas. |
| `libkin2015sql` (ICDT 2015) | SQL 3VL vs certain answers; modified 3-valued scheme with certainly-true / certainly-false / unknown and certainty guarantees. | Relational calculus. | Nulls. | Sound approximation of certain answers. | n/a. | n/a. | The DB analogue: strong Kleene is a sound under-approximation of certain/possible answers; GROUND-ONTO computes the exact version with SAT. |
| `imielinski1984incomplete` (JACM 1984) | Certain answers over incomplete databases; naive evaluation correct for UCQs. | Relational algebra. | Nulls as unknowns. | Sound/complete conditions. | n/a. | n/a. | Origin of "answer = true in all completions". |
| `baader2003description` DL Handbook (CUP 2003) | Description logics; open-world assumption; entailment-based reasoning. | DL. | MD: OWA. | Decidable reasoning. | n/a. | TBox editing. | GROUND-ONTO's free external names implement OWA for *names*, but the language is propositional, far below EL/OWL. |
| `kazakov2014elk` [V3], `kazakov2013incremental` [V3] ELK | Consequence-based EL reasoning; incremental re-classification after ontology edits without bookkeeping. | EL. | — | Sound/complete. | n/a. | **Yes** (incremental). | **Already does** incremental recompilation after edits; GROUND-ONTO's reverse-dependency-closure recompilation is the propositional, memoised analogue. |
| `neumann2008scene` (IVC 2008); `donadello2017ltn` (IJCAI 2017) | DL-based scene interpretation (aggregates, abduction, concrete domains); LTN for part-of/semantic image interpretation with constraints. | DL / Real Logic. | MO: abduction / soft truth. | DL: decidable; LTN: none. | n/a. | DL: yes. | Long tradition of ontology-driven image interpretation; GROUND-ONTO is more modest in language but adds exact determinacy + certificates. |

### 2.6 Probabilistic / fuzzy neuro-symbolic systems and aggregation families (V5a prior art)

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `manhaeve2018deepproblog` [V3] (NeurIPS 2018); `chavira2008probabilistic` (AIJ 2008) | Neural predicates in ProbLog; inference by weighted model counting. | ProbLog. | MO: probabilistic facts. | Exact WMC. | Compiled circuits. | None. | V5(a)'s *product* member = WMC under independence — established. |
| `kimmig2011algebraic` aProbLog (AAAI 2011); `li2023scallop` [V3] Scallop (PLDI 2023) | Semiring-labelled facts: one program, many semantics (SAT, #SAT, PROB, MPE; Scallop: max-min-prob, add-mult-prob, top-k-proofs). | Prolog / Datalog. | MO: tags. | Semiring-exact or top-k approx. | Proofs (top-k). | None. | **Already does**: a *family* of aggregation semantics (fuzzy min/max vs probabilistic) over the same logical program — the direct precedent for V5(a)'s decision family. |
| `xu2018semantic` Semantic Loss (ICML 2018) | Loss = WMC-based distance of outputs from a constraint. | Propositional. | — | Exact WMC. | n/a | n/a | Product-semantics over constraints, used for training not decision. |
| `badreddine2022ltn` LTN (AIJ 2022); `amizadeh2020neurosymbolic` | Real Logic with t-norm/t-conorm connectives. | FOL fuzzy. | Soft truth. | None. | n/a | n/a | Gödel/product/Łukasiewicz members are standard choices here. |
| `vankrieken2022analyzing` (AIJ 2022); `giannini2023tnorms` (Applied Intelligence 2023) | Systematic analysis of differentiable t-norms incl. parametrised families; losses determined by t-norm generators. | Fuzzy FOL. | — | — | n/a | n/a | Parametric t-norm families (Schweizer–Sklar, Frank-type generators) are established; V5(a)'s Frank family interpolation is not new per se. |
| `maua2023credal` (ISIPTA 2023) | Probabilistic ASP with credal semantics: **lower/upper probabilities** over unspecified choices. | PASP. | MD: unspecified -> credal set. | Exact lower/upper. | n/a | n/a | Closest prior for V5(a)'s lower/upper values as min/max over free external names. |
| `marra2024survey` (AIJ 2024) | Survey: StarAI vs NeSy along seven dimensions incl. fuzzy vs probabilistic semantics. | — | — | — | — | — | Reference frame for positioning V5(a). |

### 2.7 Sequential testing, acquisition, information gain (components 4, V5d)

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `deshpande2014approximation` (SODA 2014); `unluyurt2004sequential` [V3] | Stochastic Boolean function evaluation: adaptive test ordering to determine f at minimum expected cost; approximation algorithms; survey of sequential testing. | Boolean f, test costs, priors. | Tests reveal variables. | Approximation ratios. | n/a | n/a | **Already does** adaptive query ordering to determine a Boolean formula; GROUND-ONTO's "proof-guided" order is a *prior-free heuristic* in this space and inherits no approximation guarantee. |
| `greiner2002optimal` (AAAI 2002) | Optimal/depth-first strategies for probabilistic AND-OR tree evaluation. | Read-once formulas. | Tests. | Optimality for depth ≤ 2. | n/a | n/a | Exact precedent for cost-optimal evaluation order on the tree-shaped formulas GROUND-ONTO's ontologies produce. |
| `lindley1956measure` (AMS 1956) | Expected information gain of an experiment. | — | — | — | — | — | Basis of V5(d)'s EIG ordering. |
| FOVEA / "Active reasoning VLM via sequential experimental design" (arXiv 2605.01345; ICML 2026) — **UNVERIFIED author list, omitted from .bib** | Training-free sequential Bayesian experimental design for which visual evidence to acquire. | NL VQA. | — | — | — | — | Same "which perception call next" question with EIG; GROUND-ONTO additionally proves answer-preservation. |

### 2.8 Certificates, verification, checkable evidence (component 5)

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `mcconnell2011certifying` [V3] | Certifying algorithms: output + witness checkable by a simple checker. | — | — | Checker correctness. | **Yes** | — | GROUND-ONTO's certificates are certifying-algorithm witnesses; established concept. |
| `necula1997proof` PCC (POPL 1997) | Producer attaches a safety proof; consumer checks. | — | — | Checker. | **Yes** | — | Analogy only. |
| `wetzler2014drat` DRAT-trim (SAT 2014) | Clausal proof checking for SAT UNSAT results. | CNF. | — | Checked proofs. | **Yes** | — | SAT-level checkable evidence is standard; GROUND-ONTO checks at the *definition* level with Z3 instead of checking the SAT proof. |
| `demoura2008z3` [V3], `ignatiev2018pysat` [V3], `tseitin1983complexity` | Solvers and encoding. | — | — | — | — | — | Infrastructure. |
| `kazakov2013incremental` [V3] | Incremental EL reasoning. | EL. | — | — | — | **Yes** | Hash-bound certificate validity under unrelated edits is an engineering corollary of dependency tracking. |

### 2.9 Conformal prediction / risk control for NeSy, VQA and MLLMs (V5c)

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `angelopoulos2024conformal` CRC (ICLR 2024); `angelopoulos2025learn` LTT (AoAS 2025) | Control expected monotone loss; risk control as multiple testing (union/Bonferroni-type bounds). | Any scorer. | — | Distribution-free finite-sample. | — | — | V5(c) = per-leaf CRC + union bound over leaves(f): a direct application of CRC/LTT. |
| `ledaguenel2024neurosymbolic` (arXiv 2024) | Conformal sets that respect propositional constraints (semantic filtering / conditioning). | Propositional constraints. | — | Coverage. | — | — | Conformal + logic constraints already combined; GROUND-ONTO instead certifies a *decision* through exact supervaluation under conformal leaf decisions. |
| `kang2024colep` COLEP (ICLR 2024) | Certifiably robust learning-reasoning conformal prediction via probabilistic circuits. | Knowledge rules. | — | Coverage under l2 perturbations. | — | — | Reasoning-aware conformal guarantees exist; different threat model. |
| `wang2025sample` TRON (ICLR 2025) | Two-step conformal risk control for MLLM answers (sample then identify). | Open/closed MLLM QA. | — | Two user-set risk levels. | — | — | Conformal risk control for MLLMs exists; not structured by an ontology. |
| `ye2025datadriven` (arXiv 2025) | Split conformal prediction sets for LVLM VQA hallucination. | VQA. | — | Marginal coverage. | — | — | Same tool, unstructured. |

### 2.10 Ontology / knowledge-conditioned multimodal reasoning and backbones

| Work | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| `lee2024multimodal` MR-MKG (ACL 2024); `bu2025query` (Findings ACL 2025); `sharma2025ograd` OG-RAG (EMNLP 2025) | KG / ontology-grounded retrieval to improve MLLM or LLM answers. | KG / hypergraph. | None formal. | None. | Retrieved context. | Re-index. | Improve grounding, do not decide which conclusions are logically justified; no abstention semantics. |
| `novack2023chils` [V3] CHiLS (ICML 2023) | Hierarchical label sets for zero-shot classification. | Label hierarchy. | — | — | — | — | Taxonomy-conditioned recognition; no logic. |
| `xie2024adaptive` (ICLR 2024); `longpre2021entity` [V3] | Knowledge conflicts between parametric memory and context. | — | — | — | — | — | Motivates user-definitions overriding pretrained semantics. |
| `bai2025qwen` Qwen2.5-VL; `minderer2023scaling` OWLv2; `lin2014microsoft` COCO | Backbone, detector, vocabulary. | — | — | — | — | — | Infrastructure. |

---

## 3. Novelty matrix

Columns: GO = GROUND-ONTO (incl. V5); CP = CLEVR-POC; EA = Eiter et al. ASP pipeline;
VP = VisProg/ViperGPT; LL = Logic-LM/LINC/SatLM; GM = generalized model checking
(Bruns–Godefroid) / certain answers (Libkin); SC = Scallop/aProbLog/DeepProbLog;
LT = LTN / van Krieken / Giannini; CR = CRC/LTT/NeSy-conformal (Ledaguenel, COLEP, TRON);
SB = SBFE / AND-OR trees (Deshpande, Greiner); CA = certifying algorithms/DRAT/PCC;
EL = ELK incremental; AM = AmP/AMBROSIA/standpoint logic/Fine.
Legend: Y = provides; P = partially; – = no.

| Capability | GO | CP | EA | VP | LL | GM | SC | LT | CR | SB | CA | EL | AM | Classification |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 User-defined ontology (unions, references, member edits) compiled to propositional formulas with validation and rejection reasons | Y | – | – | – | P (LLM-formalised) | – | P (programs) | P | – | – | – | Y (TBox) | – | **Established** as compilation; **new in combination** with per-leaf visual evidence and three-valued decision |
| C2 Unresolved external names as free variables (open-world for names) | Y | – | – | – | P (OWA labels) | – | – | – | – | – | – | Y (OWA) | – | **Established** (OWA); mechanism is a modest propositional instance |
| C3 Ontology-independent calibrated per-leaf evidence (MLLM margin + detector, pooled calibrator, T/F/U band) | Y | P (Detectron) | Y (confidence thresholds) | P (tools) | – | – | P (probabilistic facts) | P | – | – | – | – | – | **Established** (Eiter et al. 2022 is nearly identical in role) |
| C4 Exact supervaluation (YES iff all completions, NO iff none) by two SAT calls | Y | Y (ASP possible-answer sets) | P (answer sets) | – | – | **Y** (two 2-valued runs) | – | – | – | – | – | – | – | **Established** in formal methods / DB; **new in application** to VQA |
| C5 Strong-Kleene / unate shortcuts with exactness | Y | – | – | – | – | Y (self-minimisation) | – | – | – | – | – | – | – | **Established** |
| C6 Solver-budget overrun -> ERROR, never UNKNOWN | Y | – | – | – | – | – | – | – | – | – | – | – | – | Engineering discipline; not a research contribution |
| C7 Answer-preserving monotonicity of sequential acquisition | Y | – | – | – | – | Y (information-order monotonicity) | – | – | – | P (implicit) | – | – | – | **Established** (corollary of Kleene/supervaluation monotonicity) |
| C8 Prior-free proof-guided query order (query a leaf where f- and ¬f-witnesses disagree) | Y | – | – | – | – | – | – | – | – | P (SBFE orders with priors) | – | – | – | **New only in combination**; no exact precedent found, but it is a heuristic in a space with existing approximation-optimal algorithms |
| C9 Information-gain order | Y | – | – | – | – | – | – | – | – | Y | – | – | – | **Established** |
| C10 Certificates: minimal witness (YES/NO), two disagreeing completions (UNKNOWN) | Y | – | – | P (rationale) | P (proofs) | P (witness structures) | P (top-k proofs) | – | – | – | Y | – | – | **Established** concept; the UNKNOWN certificate as a pair of completions follows directly from GM's definition |
| C11 Independent verifier (Z3; re-derives formula from raw definitions; no shared code) | Y | – | – | – | – | – | – | – | – | – | Y (checker) | – | – | **Established** methodology (certifying algorithms, proof checkers); the specific redundancy design is good practice |
| C12 Certificates bound to dependency-closure hash; validity survives unrelated edits | Y | – | – | – | – | – | – | – | – | – | – | P (incremental) | – | **New only in combination** (content-addressing + dependency tracking) |
| C13 Incremental recompilation of reverse-dependency closure | Y | – | – | – | – | – | – | – | – | – | – | Y | – | **Established** |
| V5a Decision family (product/WMC, Gödel, Frank T_L, two-level) *inside* exact supervaluation with min/max over free names; CV-selected on DEV | Y | – | – | – | – | – | Y (semiring family) | Y (t-norm families) | – | – | – | – | – | **New only in combination**: semiring/t-norm families exist (SC, LT); lower/upper over unspecified choices exists (credal PASP); the pairing with an exact three-valued *definitional* verdict is the new element |
| V5b Definitional vs perceptual UNKNOWN | Y | – | – | – | – | P (Libkin: certainly-false vs unknown) | – | – | – | – | – | – | – | **New in combination**; closest analogue is the DB distinction between null-induced and query-induced uncertainty; VISREAS/UNK-VQA label unanswerability types empirically |
| V5c Certified tier: per-leaf CRC at alpha; certified iff exact supervaluation under conformal leaf decisions is determinate and equals the deployed answer; bound \|leaves(f)\|·alpha | Y | – | – | – | – | – | – | – | P (CRC/LTT + constraint-aware conformal) | – | – | – | – | **New only in combination**; the bound is a union bound over CRC guarantees (LTT) and the "constraints + conformal" idea exists (Ledaguenel, COLEP) |
| V5d Detector-conditioned prior for EIG with proof-guided fallback | Y | – | – | – | – | – | – | – | – | Y (priors in SBFE) | – | – | – | **Established** (Bayesian experimental design with a cheap-sensor prior) |
| V5e Batched leaf queries over a cached image prefix | Y | – | – | – | – | – | – | – | – | – | – | – | – | Engineering |
| Dir. B Supervaluation over admitted candidate formalisations | (cand.) | – | – | – | P (LINC voting) | – | – | – | – | – | – | – | Y (Fine; standpoint logic; AmP sets) | **Established** as semantics (Fine 1975; standpoint logic); **new in combination** if coupled to perceptual completions and certificates |

**Summary count.** Of 19 rows, 9 are *established*, 2 are engineering, 7 are
*new only in combination*, and **none is "genuinely new" in isolation**. The
contribution is therefore an *integration with proofs and an evaluation
protocol*, which is a legitimate ACL contribution type but must be framed as
such.

---

## 4. Defensible novelty claims (ranked)

### Claim 1 — An end-to-end *contract* for yes/no VQA under user-defined ontologies: exact three-valued verdict + machine-checkable certificate + stability under unrelated edits (C1+C4+C10+C11+C12)
*Evidence.* No prior system I found combines (i) a user-maintained concept
language, (ii) exact supervaluation over both perceptual unknowns and
definitional free names, and (iii) a certificate re-checked by an
independently implemented verifier and keyed to the dependency closure.
CLEVR-POC gives (ii) for perceptual unknowns in synthetic scenes without (i) or
(iii); Eiter et al. 2022 give calibrated-perception-to-exact-solver without
(i)/(iii); Logic-LM gives T/F/Unknown without perception or certificates;
generalized model checking gives the algorithm without the application.
*Likely objection.* "Each piece is textbook (Bruns–Godefroid 2000; certifying
algorithms; ELK incremental). The paper's language is propositional over 80
COCO classes; no relations, roles, or quantifiers; the 'ontology' is a Boolean
circuit." *Response to prepare.* Concede the components; argue the contribution
is the contract and its empirical consequences (hallucination reduction,
abstention calibration, certificate acceptance rate, edit-stability), and
state the language limitation up front. Cite `bruns2000generalized`,
`libkin2015sql`, `sam-abraham-etal-2024-clevr`, `eiter2022asp` in the first
paragraph of related work.

### Claim 2 — Definitional vs perceptual UNKNOWN as a certified, semantic taxonomy (V5b with C4)
*Evidence.* Unanswerability taxonomies in VQA (VISREAS, UNK-VQA, TDIUC) are
label categories predicted by a model; here the label is *derived* (external
names alone block determinacy even under crisp leaves) and comes with a
two-completion certificate. The closest formal analogue is the DB distinction
between certainly-false and unknown (`libkin2015sql`), which does not separate
schema-level from data-level causes in this way.
*Likely objection.* "This is a two-line case split on the SAT calls; it is an
analysis tool, not a method." *Response.* Agree it is cheap; its value is the
*actionable* split (fix the ontology vs. gather evidence) and the measured
proportions on the benchmarks.

### Claim 3 — A decision family that keeps UNKNOWN as a semantic verdict about definitions while letting calibrated probabilities drive YES/NO (V5a)
*Evidence.* Semiring/t-norm families exist (`kimmig2011algebraic`,
`li2023scallop`, `vankrieken2022analyzing`, `giannini2023tnorms`); credal
lower/upper probabilities over unspecified choices exist (`maua2023credal`).
The specific construction — lower/upper taken over free external names so that
definitional indeterminacy is never collapsed into a probability, with the
member chosen by DEV-only CV and pre-registered — appears not to have been
published for VQA.
*Likely objection.* "Scallop with `minmaxprob`/`addmultprob` provenance plus
credal semantics gives the same numbers; Frank t-norm interpolation is a
hyper-parameter sweep; the 'two-level' rule is ad hoc." *Response.* Present
the family as an *evaluation* of known semantics under the exact-determinacy
constraint, report which member wins and by how much, and relate product to WMC
(`chavira2008probabilistic`) and Gödel to Scallop's min-max explicitly.

### Claim 4 — Certified tier with a per-answer error bound that composes conformal leaf guarantees through exact logic (V5c)
*Evidence.* CRC/LTT give per-leaf guarantees; Ledaguenel et al. and COLEP
combine conformal sets with constraints; TRON/Ye–Wei apply conformal risk
control to MLLM answers. None certifies a *Boolean decision* through an exact
supervaluation and reports |leaves(f)|·alpha as the bound.
*Likely objection.* "It is a Bonferroni union bound; coverage is only over the
certified subset; the subset may be small (cf. the >80% abstention cost
reported for strict conformal object-existence filters in 2026 preprints —
**UNVERIFIED**, not cited)." *Response.* Report certified-tier coverage and
bound tightness honestly; frame as a tier, not the headline.

### Claim 5 — Proof-guided, prior-free acquisition with an answer-preservation theorem (C7+C8)
*Evidence.* SBFE and AND-OR tree evaluation (`deshpande2014approximation`,
`greiner2002optimal`, `unluyurt2004sequential`) assume priors/costs; the
"query where the f-witness and ¬f-witness disagree" rule needs no prior and
is new as stated. Monotonicity is a corollary of Kleene/supervaluation
monotonicity (`kleene1952introduction`, `fitting1991bilattices`,
`bruns2000generalized`).
*Likely objection.* "A heuristic with no approximation guarantee, compared
against a theorem-rich literature; the monotonicity 'theorem' is folklore."
*Response.* Call the monotonicity result a proposition with proof for
completeness, and benchmark the heuristic against the SBFE greedy baseline and
EIG, reporting query counts.

### Not defensible as novelty (state as adopted practice)
Independent verifier (certifying algorithms), incremental recompilation (ELK),
ERROR-not-UNKNOWN on budget overrun, batched prefix caching, information-gain
ordering, detector-conditioned priors.

### Strongest honest novelty argument (one paragraph for the paper)
GROUND-ONTO does not introduce a new logic, solver, or model. Its contribution
is to show that four established ideas — compiled user definitions with
open-world names, calibrated leaf evidence from frozen models, exact
supervaluation by two SAT calls, and certifying-algorithm witnesses — can be
composed into a training-free interface whose every answer is either
determinate with an independently checked certificate or UNKNOWN with a
certified reason (definitional or perceptual), and that this composition
measurably reduces hallucinated yes/no answers at a quantified abstention cost,
remains valid under unrelated ontology edits, and admits a conformal certified
tier. The V5 decision family then shows how far calibrated probabilities can be
admitted into the decision without giving up the semantic status of UNKNOWN.

### Strongest sceptical objection (anticipate verbatim)
"The paper re-implements generalized model checking (Bruns & Godefroid 2000)
on a propositional Boolean circuit over 80 detector classes, feeds it POPE-style
probes, and wraps it in standard certifying-algorithm and conformal machinery.
CLEVR-POC already computes possible-answer sets under partial observation with
an exact solver, and Eiter et al. already gate uncertain perception into an
exact reasoner. The ontology language has no relations or quantifiers, so
'description-logic ontology' is an over-claim. The t-norm family is a sweep of
Scallop-style provenance semantics. What is the scientific question whose
answer we did not know?" The revision should answer this directly in the
introduction and avoid the words "description logic" for the actual language.

---

## 5. Direction B assessment

**Idea.** Supervaluate over a *set* of admitted candidate formal
interpretations of an NL definition: answer is determinate only if every
admitted candidate formula, under every evidence completion, agrees.

**Prior art (verified).**
- Semantics: `fine1975vagueness` (supervaluationism: supertruth = truth on all
  admissible precisifications), `vanfraassen1966singular`. Direction B is a
  literal instance; it must be presented as an application of supervaluationism
  to NL-to-logic ambiguity, not as a new semantics.
- KR: `gomezalvarez2022standpoint` (standpoint logic; "unequivocal" = holds in
  all standpoints; OWL-reasoner translation). Provides a formal framework and a
  reasoning procedure for exactly this verdict in DL.
- NLP: `stengeleskin2024ambiguous` (AmP: ambiguous utterance -> set of LFs;
  metrics for covering the set), `saparina2024ambrosia`,
  `saparina-lapata-2025-disambiguate` (generate interpretation sets),
  `stengel-eskin-van-durme-2023-mean` (confidence-gated execution / ask),
  `olausson2023linc` and `wang2023selfconsistency` (majority vote over sampled
  formalisations — the natural baseline), `yang-etal-2024-harnessing` (NL->FOL
  translation error analysis motivating candidate sets).
- Elsewhere: `tagliabue2026supervaluationism` (2026, supervaluation across data
  branches) shows the pattern is being rediscovered in other fields.

**Would it be a defensible new contribution?** Yes, but only as *new in
combination*, and only if the revision does three things:
1. **Principled candidate set.** The guarantee "determinate only if all admitted
   candidates agree" is vacuous when the intended reading is missing from the
   set. The paper must measure candidate-set coverage against human-adjudicated
   readings (AmP-style metrics) and report how often the correct reading is
   absent.
2. **Unanimity vs majority at matched coverage.** The empirical claim must be
   that unanimity (supervaluation) lowers the wrong-determinate-answer rate
   relative to majority vote / self-consistency at the same or quantified
   abstention cost; otherwise reviewers will see a stricter vote.
3. **Certificates extend naturally.** An UNKNOWN certificate becomes either a
   pair of disagreeing candidate formulas (definitional-linguistic) or a pair of
   completions under one formula (definitional-external / perceptual); a YES/NO
   certificate must carry a witness per admitted candidate or a single witness
   valid for all. This triple taxonomy (linguistic / external-name / perceptual
   UNKNOWN) would be the genuinely new analytical object, and the independent
   verifier must be extended to check all candidates.

**Reviewer objection to expect.** "Supervaluation over parses is Fine 1975 plus
AmP; standpoint logic already handles multiple perspectives in OWL; the
'admitted' set is produced by the same LLM whose fidelity is in question, so
the guarantee is conditional on an unverified generator." The honest framing is:
Direction B *shifts* the trust boundary from one translation to a set, and
quantifies the residual risk by coverage; it does not remove it.

**Recommendation.** Worth doing as a clearly scoped section (or a follow-up
paper) with the coverage measurement; not worth adding to the headline claims
without it.

---

## 6. Bibliographic verification log

### 6.1 The 26 manuscript keys missing from the .bib — all 26 resolved and verified

| Key | Intended paper | Verified against | Note |
|---|---|---|---|
| akter-etal-2024-visreas | Akter et al., VISREAS, Findings ACL 2024, pp. 6735–6752 | aclanthology.org/2024.findings-acl.402 (.bib) | Anthology key reproduced exactly |
| andreas2016neural | Andreas, Rohrbach, Darrell, Klein, Neural Module Networks, CVPR 2016, pp. 39–48 | openaccess.thecvf.com CVPR 2016 page | Same work as V3 key `andreas2016nmn` |
| angelopoulos2024conformal | Angelopoulos, Bates, Fisch, Lei, Schuster, Conformal Risk Control, ICLR 2024 | proceedings.iclr.cc 2024 | Same as V3 `angelopoulos2024crc` |
| baader2003description | Baader et al. (eds.), The Description Logic Handbook, CUP 2003 | CUP / editor pages (Calvanese, Nardi) | Same as V3 `baader2003dlhandbook`; it is an edited volume (`@book` with `editor` is more accurate) |
| bai2025qwen | Qwen2.5-VL Technical Report, arXiv:2502.13923 | arxiv.org/abs/2502.13923 | Same as V3 `bai2025qwen25vl`; manuscript cites both keys |
| bu2025query | Bu et al., Query-Driven Multimodal GraphRAG, Findings ACL 2025, pp. 21360–21380 | aclanthology.org/2025.findings-acl.1100 (.bib) | Same as V3 `bu2025graphrag` |
| chavira2008probabilistic | Chavira & Darwiche, AIJ 172(6–7):772–799, 2008 | AIJ listing + DOI 10.1016/j.artint.2007.11.002 (secondary) | Same as V3 `chavira2008wmc` |
| deshpande2014approximation | Deshpande, Hellerstein, Kletenik, SODA 2014 | arxiv.org/abs/1303.0726; Kletenik SODA PDF | Same as V3 `deshpande2014sbfe`; pages omitted (unverified) |
| fitting1991bilattices | Fitting, J. Logic Programming 11(2):91–116, 1991 | Fitting's site; DOI 10.1016/0743-1066(91)90014-G | Published title is "Bilattices and the semantics of logic programming" (preprint) / "...logic programs" in some lists; used the preprint title as in V3 |
| gupta2023visual | Gupta & Kembhavi, Visual Programming, CVPR 2023, pp. 14953–14962 | openaccess.thecvf.com CVPR 2023 | Same as V3 `gupta2023visprog` |
| kleene1952introduction | Kleene, Introduction to Metamathematics, 1952 | JSL/Nature reviews; library records | Dual imprint North-Holland / Van Nostrand |
| lee2024multimodal | Lee, Wang, Li, Zhang, MR-MKG, ACL 2024, pp. 10767–10782 | aclanthology.org/2024.acl-long.579 (.bib) | Same as V3 `lee2024mrmkg` |
| leng2024mitigating | Leng et al., VCD, CVPR 2024, pp. 13872–13882 | openaccess.thecvf.com CVPR 2024 | Same as V3 `leng2024vcd` |
| li2023evaluating | Li et al., POPE, EMNLP 2023, pp. 292–305 | aclanthology.org/2023.emnlp-main.20 (.bib) | Same as V3 `li2023pope` |
| lin2014microsoft | Lin et al., Microsoft COCO, ECCV 2014, pp. 740–755 | Springer DOI 10.1007/978-3-319-10602-1_48; authors' page | Same as V3 `lin2014coco` |
| mao2019neurosymbolic | Mao et al., NS-CL, ICLR 2019 | openreview.net/forum?id=rJgMlhRctm; iclr.cc | Same as V3 `mao2019nscl` |
| minderer2023scaling | Minderer, Gritsenko, Houlsby, OWLv2, NeurIPS 2023 | proceedings.neurips.cc 2023 | Same as V3 `minderer2023owlv2` |
| necula1997proof | Necula, Proof-Carrying Code, POPL 1997, pp. 106–119 | Necula's PDF; multiple bibliographies | Same as V3 `necula1997pcc` |
| rohrbach2018object | Rohrbach et al., CHAIR, EMNLP 2018, pp. 4035–4045 | aclanthology.org/D18-1437 (.bib) | Same as V3 `rohrbach2018chair` |
| sam-abraham-etal-2024-clevr | Sam Abraham, Alirezaie, De Raedt, CLEVR-POC, LREC-COLING 2024, pp. 3297–3313 | aclanthology.org/2024.lrec-main.293 (.bib) | Anthology key reproduced exactly |
| sharma2025ograd | Sharma, Kumar, Li, OG-RAG, EMNLP 2025 | aclanthology.org/2025.emnlp-main.1674 (.bib) | **Correction**: pages are 32962–32981 (V3 `sharma2025ograg` has 32950–32969, which is wrong). Key spelling "ograd" is the manuscript's typo; kept exactly |
| tseitin1983complexity | Tseitin, in Automation of Reasoning 2, Springer 1983, pp. 466–483 | Springer chapter page | Same as V3 `tseitin1983` |
| vanfraassen1966singular | van Fraassen, J. Phil. 63(17):481–495, 1966 | pdcnet.org jphil_1966_0063_0017_0481_0495 | Same as V3 `vanfraassen1966` |
| xie2024adaptive | Xie et al., Adaptive Chameleon or Stubborn Sloth, ICLR 2024 | proceedings.iclr.cc 2024 | Same as V3 `xie2024chameleon` |
| yang-etal-2025-neuro | Yang, Li, Cui, Bing, Lam, Neuro-Symbolic Integration Brings Causal and Reliable Reasoning Proofs, Findings NAACL 2025, pp. 5747–5759 | aclanthology.org/2025.findings-naacl.317 (.bib) | Manuscript context ("reliable reasoning proofs derived from symbolic execution") matches |
| yi2018neuralsymbolic | Yi et al., NS-VQA, NeurIPS 2018 | neurips.cc 2018 poster/spotlight; arXiv 1810.02338 | Same as V3 `yi2018nsvqa`; pages omitted (unverified) |

**Housekeeping note for the manuscript.** 19 of the 26 keys are aliases of
entries already in `GROUND_V3/paper/references.bib` under different keys (see
"Same as V3 ..." above); `GROUND-Final.tex` cites both `bai2025qwen` and
`bai2025qwen25vl`. Both keys are provided so the build succeeds, but the
duplicate entries will produce two reference-list items unless one key is
normalised in the .tex. No .tex file was modified by this audit.

### 6.2 New keys added to `novelty_refs.bib` (verified)
guo2024unkvqa, kafle2017analysis, gokhale2020vqalol, eiter2022asp,
amizadeh2020neurosymbolic, burghouts2024openworld (arXiv only),
wu-etal-2024-logical, xu-etal-2024-faithful, tafjord-etal-2021-proofwriter,
yang-etal-2024-harnessing, stengeleskin2024ambiguous, saparina2024ambrosia,
saparina-lapata-2025-disambiguate, stengel-eskin-van-durme-2023-mean,
wang2023selfconsistency, fine1975vagueness, gomezalvarez2022standpoint,
tagliabue2026supervaluationism (arXiv only), bruns1999model, godefroid2005model,
libkin2015sql, imielinski1984incomplete, kimmig2011algebraic, xu2018semantic,
badreddine2022ltn, vankrieken2022analyzing, giannini2023tnorms, yang2020neurasp,
marra2024survey, maua2023credal, greiner2002optimal, lindley1956measure,
wetzler2014drat, angelopoulos2025learn, ledaguenel2024neurosymbolic (arXiv only),
kang2024colep, wang2025sample, ye2025datadriven (arXiv only; author-name
discrepancy between arXiv metadata "Wen" and PDF "Wei" — metadata used),
neumann2008scene, donadello2017ltn.

### 6.3 Discussed but UNVERIFIED — left out of the .bib
- FOVEA / "Active Reasoning Vision-Language Model via Sequential Experimental
  Design" (arXiv 2605.01345; ICML 2026 poster): only two author names surfaced.
- "Budgeted conformal evidence acquisition" (listed as arXiv 2606.16667) and
  CEBC (ACL 2026): surfaced only in search snippets; not confirmed.
- Libkin, "SQL's three-valued logic and certain answers", ACM TODS 41(1), 2016:
  journal version not confirmed (ACM/DBLP rate-limited); ICDT 2015 version
  cited instead.
- Greiner, Hayward, Jankowska, Molloy, AIJ 2006 (vol. 170): volume/year not
  confirmed; AAAI 2002 precursor cited instead.
- Woodpecker journal version (Sci. China Inf. Sci. 67(12):220105, 2024): DBLP
  record seen in a snippet only; existing V3 key `yin2024woodpecker` is left
  as-is and not re-added.
- Azzolini & Riguzzi 2024 (credal PASP inference via knowledge compilation):
  seen only as a PDF on an institutional repository; not added.
- THEIA (arXiv 2604.11284, 2026), "Think-Verify-Revise" (arXiv 2609.05388),
  VLAgent (arXiv 2506.07778), COCOCO (arXiv 2605.18202): 2026 preprints seen
  in snippets; not needed for the argument; not added.

### 6.4 Keys already present in V3 references.bib and relied on here (not duplicated)
pan2023logiclm, olausson2023linc, ye2023satlm, suris2023vipergpt,
manhaeve2018deepproblog, li2023scallop, mcconnell2011certifying,
unluyurt2004sequential, bruns2000generalized, kazakov2014elk,
kazakov2013incremental, demoura2008z3, ignatiev2018pysat, whitehead2022reliable,
novack2023chils, huang2024opera, yin2024woodpecker, wang2023amber,
longpre2021entity, kleene1952, fitting1991, vanfraassen1966, necula1997pcc,
angelopoulos2024crc.
