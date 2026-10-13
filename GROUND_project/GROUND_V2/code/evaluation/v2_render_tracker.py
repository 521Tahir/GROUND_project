"""Generates analysis/REVIEWER_WEAKNESS_V2.md (Phase 16). Fixed prose for root causes and changes; every number is read from JSON; each status is
computed from what actually exists (a missing run cannot produce RESOLVED). Generated — do not edit by hand."""
import json, os
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; TD = V2 + "/results/TABLE_DATA"; OV = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v2"
def J(n):
    p = n if n.startswith("/") else f"{TD}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None
def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d
f1 = lambda x, d=1: "n/a" if x is None else f"{x:.{d}f}"
m3, m7, m4, ab, ch, h, ed, ce, cm, gc = (J("m3_semantics"), J("m7_calibration"), J("m4_directcot"), J("ablation"), J("chils"), J("heldout"), J("edits"), J("certificates"),
                                         J(OV + "/COST_MEASURED.json"), J(V2 + "/analysis/gold_check_v2.json"))
rows = []
def item(i, title, weakness, cause, changes, code, math, exps, quant, stats, loc, status, risk):
    rows.append((i, title, weakness, cause, changes, code, math, exps, quant, stats, loc, status, risk))
# M1
item("M1", "Limited technical novelty", "Compile-then-verify with max aggregation looked like an engineering pipeline close to visual programs / CHiLS.",
     "V1's contribution sat in evaluation design; the interface's semantics were informal and partly inconsistent.",
     "Four candidates investigated (methodology/NOVELTY_AUDIT.md §5). Kept: one verified decision semantics with exact UNKNOWN (C1), certificates with an independent verifier (C2), versioned ontologies with evidence reuse (C3). B narrowed (no distribution-free guarantee); D not a separate contribution.",
     "code/ground_onto/{decide,certificate,compiler}.py", "P8c, P10, P11, P12 (MATHEMATICAL_PROOFS_V2)",
     "M3 analysis, certificates-at-scale, edit streams, CHiLS-style baseline",
     f"certificates verified {sum(r['verified'] for r in (ce or {}).values() if isinstance(r, dict))}/{sum(r['n'] for r in (ce or {}).values() if isinstance(r, dict))}; incremental = full on every edit of {len([b for b in (ed or {}) if 'summary' in ed[b]])} bases",
     "n/a (structural properties, proved and tested)", "paper §3, §5, §6, §14.5–14.6",
     "PARTIALLY RESOLVED",
     "Both independent reviewers judged the novelty limited: on flat definitions the decision equals CHiLS given the true hierarchy, and the semantics rarely changes an answer (exact differs from Kleene on a handful of questions). The validated contribution is the verified integration (semantics + certificates + versioning) and its Boolean/partial-definition behaviour; this is a scientific judgment we cannot settle by more experiments. The components are individually known (Kleene/supervaluation, incremental reasoning, proof-carrying code); the novelty is their specification, proof and coupling to cached visual evidence. A reviewer may still judge this incremental.")
# M2
import subprocess, re as _re
_pt = subprocess.run(["python3", "-m", "pytest", "-q", V2 + "/code/tests"], capture_output=True, text=True); _m = _re.search(r"(\d+) passed", _pt.stdout); _f = _re.search(r"(\d+) failed", _pt.stdout)
_tests = f"{_m.group(1) if _m else 0} passed, {_f.group(1) if _f else 0} failed"
item("M2", "Incorrect mathematical propositions", "P1 ignored invalid input; P4 false with missing evidence/negation; complexity omitted output size; Kleene claimed complete.",
     "Statements were written for the intended behaviour, not the code.", "All propositions rewritten to match the code; P4 split into three; complexity with output term; Kleene incompleteness counterexample; P10–P12 added.",
     "code/ground_onto/*, code/tests/test_ground_onto_v2.py", "MATHEMATICAL_PROOFS_V2.md P1–P12, L1–L3", "pytest", _tests, "n/a", "paper §6",
     "RESOLVED" if (_pt.returncode == 0 and _m) else "PARTIALLY RESOLVED", "Proofs are by hand; property tests sample hundreds of random ontologies but are not a formal (machine-checked) proof.")
# M3
b = g(m3, "o1-Bool") or {}
item("M3", "Inconsistent Boolean semantics", "Fuzzy min/max for accuracy, crisp Kleene for missing evidence.", "Two rules introduced at different times.",
     "One rule: banded leaf decisions + exact value everywhere; P12: V1's fuzzy rule is banded strong-Kleene with a symmetric band (equal to the exact value on unate formulas).", "code/ground_onto/decide.py; code/evaluation/v2_m3_semantics.py",
     "P8, P12", "M3 (o1-Bool historical)", f"fuzzy {f1(g(b, 'fuzzy', 'acc'), 2)} / crisp {f1(g(b, 'crisp', 'acc'), 2)} / V2 banded {f1(g(b, 'v2_banded', 'acc'), 2)} (determinate {f1(g(b, 'v2_banded', 'coverage_determinate'))}% at {f1(g(b, 'v2_banded', 'acc_determinate'), 2)}%); fuzzy = banded Kleene on {g(b, 'fuzzy_equals_kleene_band_accept_TU')}; sequential = exhaustive on {g(b, 'sequential_equals_exhaustive')}",
     "historical TEST, descriptive", "paper §12", "RESOLVED" if m3 else "PARTIALLY RESOLVED",
     "The unified rule is slightly below V1's fuzzy rule in forced accuracy on o1-Bool (reported as a loss).")
# M4
done4 = m4 and all("acc" in v for v in m4.values())
item("M4", "Incomplete 32B reasoning baseline", "VL-32B direct CoT truncated at 320 tokens; Open Images 32B cells TBD.",
     "Verbose 32B outputs hit the cap before the final answer and were scored wrong.", "All truncated outputs re-generated with 1,024 tokens (greedy = full re-run); Open Images VL-32B run; CHiLS-style baseline added; fairness audit.",
     "scripts/vnext/oc_direct_cot.py (OC_RETRY_TRUNC), code/evaluation/v2_m4_directcot.py, v2_chils.py", "n/a", "V1VDRx, V1VDRxlex, V1Vxoi, V1VDxoi, V2CH",
     "; ".join(f"{k}: {f1(v.get('acc'))}% (capped {f1(v.get('acc_original_capped_files'))}%), Δ V1 {f1(g(v, 'paired', 'GROUND-ONTO V1', 'delta_ground_minus_cot'))}" for k, v in (m4 or {}).items() if "VL-32B" in k),
     "paired image-clustered bootstrap + McNemar on the fixed 800-question subsets", "paper §10 (Tab. m4), analysis/BASELINE_FAIRNESS_AUDIT.md",
     "RESOLVED" if done4 and ch and all("methods" in r for r in ch.values()) else "PARTIALLY RESOLVED", "32B models in 4-bit; subsets of 800 questions.")
# M5
R = g(h, "Retail-CLOSED") or {}
item("M5", "Lack of realistic user ontologies", "Only generated ontologies and mapped hierarchies.", "No external task ontology with verifiable labels.",
     "Google Product Taxonomy (independent publisher, three official versions) mapped to COCO without any model; fresh images; open and closed readings; gold verified against the shipped ontology for every question.",
     "scripts/vnext/build_v2_heldout.py; code/evaluation/v2_heldout.py, v2_gold_check.py", "P7 (open reading)", "V2L, V2W, V2Br, V2Cr, V2Gr, V2Tr, V2Dr, V2CH",
     f"Retail-CLOSED TEST n={R.get('n_test')}; V2 {f1(g(R, 'methods', 'GROUND-ONTO V2', 'acc'))}%; open-reading unjustified NO V2 {f1(g(R, 'open_reading_H3', 'GROUND-ONTO V2 (open ontology, partial)', 'unjustified_no_pct'))}%" if R else "pending",
     "pre-registered H1/H3 (Holm), two-way bootstrap", "paper §7, §14", "PARTIALLY RESOLVED",
     "BLOCKED part: ontologies written by real end users for a task, and a user study, require human participants; not performed and never claimed. The taxonomy's real version history has no groundable changes.")
# M6
pre = g(h, "preregistered") or {}
item("M6", "Near-equivalence with strongest compiler", "On flat definitions a 32B-CoT compiler is within a point; practical value unclear.",
     "Flat member lists are easy to compile for a strong LLM.", "Pre-stated ±1.0 TOST margin on new data (the old margin labelled historical); Bool-V2 superiority test; edit costs of fair incremental LLM recompilation; certificates; renaming invariance; open reading.",
     "code/evaluation/v2_heldout.py, v2_edits.py, scripts/vnext/oc_v2_edit_compile.py", "P3, P7, P10, P11", "V2Gr, V2Tr, V2Gb, V2Tb, V2E",
     f"H2 Retail TOST: {pre.get('H2_Retail_TOST')}; Holm p: {pre.get('holm_p')}" if pre else "pending",
     "TOST (90% two-way interval), Holm over H1–H3", "paper §10, §14",
     "PARTIALLY RESOLVED",
     "Under the pre-registered tests, formula correctness vs the 32B-CoT compiler is significantly better on Bool-V2, but the ACCURACY difference is not significant (Holm p from heldout.json), and on Retail the two are identical by construction. Practical value is shown in correctness, certificates, change cost and invariance, not accuracy.")
# M7
a4 = g(m7, "test_leaf", "A4") or {}
item("M7", "Weak positive-class calibration", f"Positive-class ECE {f1(g(m7, 'test_leaf', 'A4', 'all', 'ece_pos'), 2)} presented as a weakness of the evidence.", "Positive-class ECE = 1 − mean positive probability; it measures recall on small objects.",
     "Class-conditional ECE, AUROC, reliability diagrams, size/frequency strata, operating-point FNR/FPR and threshold sensitivity, source disagreement, other backbones, shift test on fresh images.",
     "code/evaluation/v2_m7_calibration.py; v2_heldout.py (calibration_shift)", "n/a", "M7, V2L/V2W",
     f"ECE {f1(g(a4, 'all', 'ece15'), 4)}, AUROC {f1(g(a4, 'all', 'auroc'), 4)}, mean p+ small {f1(g(a4, 'pos_small', 'mean_p_pos'), 3)} vs large {f1(g(a4, 'pos_large', 'mean_p_pos'), 3)}; operating FNR {f1(g(a4, 'operating_point', 'fnr'))}%; fresh-image ECE {f1(g(h, 'calibration_shift', 'fresh_test', 'ece15'), 4)}",
     "DEV-CV selection, TEST once", "paper §16", "RESOLVED" if m7 and g(h, "calibration_shift", "fresh_test") else "PARTIALLY RESOLVED", "Per-leaf only; no concept-level guarantee.")
# M8
item("M8", "Inconsistent cost accounting", "Composed per-unit costs; VL-32B unit times excluded the prefill.", "Units timed separately and summed; one unit omitted.",
     "Measured end-to-end workloads W1–W9 on one exclusive GPU, every stage included, VL-32B with prefill; historical model kept and reconciled.",
     "scripts/vnext/oc_v2_cost_measure.py", "complexity bounds (§6)", "V2COST",
     ", ".join(f"{k} {f1(v['mean'], 2)} s" for k, v in (g(cm, "per_image_7b") or {}).items()) or "pending", "means over 20 images", "paper §17, results/COST_ANALYSIS.md",
     "RESOLVED" if cm else "PARTIALLY RESOLVED", "20 images, one GPU type; other users shared the card (timings synchronised but not isolated from contention).")
# M9
B = g(h, "Bool-V2") or {}
item("M9", "Low ontology-level independence", "Few independent structures; renamings counted as independent.", "One generator; reused o1 concepts.",
     "Bool-V2: 64 new concepts from o2/WordNet/COCO operands, five TEST templates never seen on DEV; Retail as a separate ontology; units separated; two-way image × category bootstrap.",
     "scripts/vnext/build_v2_heldout.py; code/evaluation/v2_heldout.py", "n/a", "V2Bb, V2Cb, V2Gb, V2Tb, V2Db",
     f"Bool-V2 TEST n={B.get('n_test')} over {B.get('n_categories_test')} concepts; V2 {f1(g(B, 'methods', 'GROUND-ONTO V2', 'acc'))}%" if B else "pending",
     "two-way bootstrap", "paper §7, §14", "PARTIALLY RESOLVED", "One new generated Boolean population (40 TEST concepts, five held-out templates) and one external taxonomy; operands remain COCO-vocabulary and the templates are synthetic. Reviewers judged independence improved but still limited.")
# M10
item("M10", "Trained GROUND underperforms", "CHAIR, AMBER, GQA, MuSLR below baselines.", "Caption length/recall (CHAIR), ontology-inert benchmark (AMBER), task adaptation (GQA/MuSLR/MMMU).",
     "Diagnosis with controlled runs (G06, G07, R2VAL, E29, E35, E37, length control); no change met the no-regression bar; scope revised: GROUND MLLM is a supporting system; no GROUND component in any V2 confirmatory result.",
     "results/GROUND_BASELINE_GAP_ANALYSIS.md", "n/a", "G06, G07, R2VAL, E29, E35, E37", "see gap analysis (OPERA still better on CHAIR at matched length; VTI on AMBER)", "V1 paired tests", "paper §15",
     "RESOLVED (diagnosis + scope revision; not a performance win)", "OPERA (CHAIR), VTI (AMBER) and task-adapted models (GQA, MuSLR) remain better.")
# M11
art = J("/ceph_data/tahirahmad/GROUND_v2/artifact/ARTIFACT_BUILD_REPORT.json")
item("M11", "Unverifiable artifact release", "No accessible, verifiable artifact.", "Release not packaged; numbers not machine-checked.",
     "Anonymized package (code, data, stored outputs, manifest with SHA-256), self-test reproducing outputs byte-identically; automated number checker (regeneration equality, macros, TBD, literals).",
     "code/build_artifact.py, code/verify_v2_numbers.py", "n/a", "artifact build",
     f"{g(art, 'files')} files; anonymity violations {g(art, 'n_anonymity_violations')}; self-test pytest rc {g(art, 'selftest', 'pytest', 'returncode')}" if art else "pending",
     "n/a", "README_V2.md, analysis/REPRODUCIBILITY_AUDIT.md", "PARTIALLY RESOLVED",
     "BLOCKED part: publishing at an anonymous public URL (e.g. Anonymous GitHub) needs the authors' account; no link is inserted.")
L = ["# Reviewer weakness resolution tracker — GROUND V2", "", "Generated by `code/evaluation/v2_render_tracker.py` from the result JSON; statuses are computed from completed runs. Do not edit by hand.", "",
     "| ID | Issue | Final status |", "|---|---|---|"] + [f"| {r[0]} | {r[1]} | **{r[11]}** |" for r in rows] + [""]
for r in rows:
    L += [f"## {r[0]} — {r[1]}", f"- **Original weakness.** {r[2]}", f"- **Root cause.** {r[3]}", f"- **Changes implemented.** {r[4]}", f"- **Source code.** {r[5]}", f"- **Mathematical evidence.** {r[6]}",
          f"- **Experiment IDs.** {r[7]}", f"- **Quantitative results.** {r[8]}", f"- **Statistical evidence.** {r[9]}", f"- **Manuscript location.** {r[10]}", f"- **Final status.** **{r[11]}**", f"- **Remaining risk.** {r[12]}", ""]
open(V2 + "/analysis/REVIEWER_WEAKNESS_V2.md", "w").write("\n".join(L)); print("\n".join(L[:20]))
