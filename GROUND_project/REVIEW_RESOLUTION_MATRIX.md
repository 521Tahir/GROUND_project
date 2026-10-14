# REVIEW_RESOLUTION_MATRIX (GROUND-V4)

Status legend: DONE (evidence exists) · CODE (method implemented and property-tested; experiment pending) · PLAN (designed, not started) · BLOCKED (needs authors/resources).

| Item | Resolution | Evidence / where | Status |
|---|---|---|---|
| W1 circularity (gold = own rule; no human validation; baselines not told the semantics) | C6 human-validation protocol + interface; 3-family VLM panel as labelled stand-in; report all methods vs formal and panel/human gold; every baseline prompt contains the three-state semantics with 3 worked examples | `benchmarks_v4/` (annotation package), T8 | PLAN (GPU for panel; humans BLOCKED) |
| W2 thin novelty | C1 credal supervaluation (unifies supervaluation, WMC, open-world; exact vertex theorem; recovery of V3) · C2 counting/attribute/intersection fragment decided exactly by two SMT queries · C3 conformal risk-certified answers · C4 CEGTR | `GROUND_V4/credal`, `fragment_v4`, `conformal`, `cegtr`; tests 9 + 4 + 7 + 5 | CODE |
| W3 fair baseline nearly ties | C4 CEGTR as the NL deployment; T3 vs B2/B2-CoT/Logic-LM/ViperGPT-style | first CPU result: necessary conditions sound (0 false alarms on 39 correct, 0 on references); hard conditions catch 0/16 B2-CoT errors, advisory coverage flags 10/16 (3/39 false flags) → `GROUND_V4/results/v4_cegtr_detectability.json` | CODE (+partial evidence) |
| W4 weak baselines + prompt confound | bf16/TP=2 32B, Qwen3-VL, Qwen3 thinking, R1-distill, few-shot, 2,048-token CoT, full sets, corrected open-world evidence prompt + original as separate rows | `baselines_v4/` | BLOCKED (GPUs 6–7 queue denied; 8–9 full of other jobs; no API keys) |
| W5 pre-registered operating point dominated | primary system = certified tier (CRC decisions + exact supervaluation) + credal tier (Venn–Abers + external intervals); band/crisp/WMC/Kleene as ablations; pre-registered (a,b,alpha) rule | `credal`, `conformal` | CODE |
| W6 certificates certify the easy part | C3: certificate carries alpha and a per-answer risk bound |leaves(f)|·alpha (valid under per-leaf CRC; the |W|·alpha version in the brief is not valid because W is data-dependent — stated as such); verifier recomputes the bound | `conformal/conformal.py`, simulation tests | CODE |
| W7 ecological validity | C1 open-vocabulary expansion of external names with residual openness rho; PartialMix-LVIS (1,203 classes, LVIS federated negatives); GPT real "other" nodes; safety + inventory policies in NL + formal; real/misleading names on half of every benchmark | `benchmarks_v4/` | PLAN |
| W8 pre-registration unverifiable | `PREREGISTRATION.md` with commit hash before outputs + `preregistration_v4.pdf` for OSF/AsPredicted (registry URL placeholder) | — | PLAN |
| W9 fit and focus | new self-contained paper `paper_v4/` without version history, review rounds or the trained model | — | PLAN |
| Minor: "no training" vs trained calibrator | wording: "no training of the reasoner; a 3-parameter calibrator and conformal thresholds are fitted on DEV" | paper | PLAN |
| Minor: tau grid vs selected values | V4 uses CRC thresholds, not a grid; report selected values with their rule | paper | PLAN |
| Minor: A0 not checked | measure leaf co-labelling violations of A0 in COCO/LVIS (same box labelled with two classes) | CPU | PLAN |
| Minor: two-image cost table | equal-caching cost on ≥100 images (V3 already has 20) | GPU | BLOCKED |
| Minor: related work | open-world/unanswerable KBQA, LLMs as DL/OWL reasoners, credal networks, conformal VQA, CEGIS | paper | PLAN |
| Minor: 7B translator unparseable | report parse failures separately; constrained decoding grammar for all translators | `cegtr/` | PLAN |
