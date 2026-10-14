"""Writes GROUND_V3/V3_RESULTS_REGISTRY.csv: one row per reported result, with its value read from the result JSON, the JSON path,
the producing script, the data status (confirmatory / post-hoc on V3 TEST / post-review on inspected V2 data / historical) and the GPU run IDs."""
import json, csv, os
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; T = V3 + "/results/TABLE_DATA"; OV3 = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v3"
def J(p): return json.load(open(p)) if os.path.exists(p) else {}
def g(d, path):
    for k in path:
        if isinstance(d, list): d = d[int(k)]
        elif isinstance(d, dict) and k in d: d = d[k]
        else: return None
    return d
H3, PH, CM, CE, EC, AQ, RV, OF = (J(f"{T}/{n}.json") for n in ("v3_heldout", "v3_posthoc", "v3_compiler_matched", "v3_certificates", "v3_exact_compat", "v3_acquisition", "v3_real_versions", "v3_open_and_failures"))
CO = J(f"{OV3}/COST_V3.json")
R = []
def row(rid, desc, src, path, script, status, runs=""):
    d = {"v3_heldout.json": H3, "v3_posthoc.json": PH, "v3_compiler_matched.json": CM, "v3_certificates.json": CE, "v3_exact_compat.json": EC, "v3_acquisition.json": AQ,
         "v3_real_versions.json": RV, "v3_open_and_failures.json": OF, "COST_V3.json": CO}[src]
    v = g(d, path); R.append({"id": rid, "description": desc, "value": json.dumps(v) if not isinstance(v, (int, float, str)) else v, "source": src, "json_path": "/".join(map(str, path)),
                              "script": script, "status": status, "gpu_runs": runs})
CONF = "confirmatory (pre-registered, V3 TEST)"; PHS = "post-hoc (V3 TEST, exploratory)"; PR = "post-review (V2 fresh data, inspected)"
GP = "V3L V3W"
pm = ["PartialMix", "methods"]
for k, nm in (("GROUND-ONTO V3 (exact, three-state)", "V3"), ("GROUND-ONTO V3 with strong-Kleene only (ablation)", "Kleene"), ("(a) B1-c-open binary (forced)", "B1c-bin"),
              ("(b) (a) with NO read as UNKNOWN", "B1c-conv"), ("(c) three-way prompt (argmax)", "B1c-tri"), ("(d) (a) + confidence abstention at V3 coverage", "B1c-abst")):
    for m in ("acc3", "yes_recall", "justified_no_recall", "unknown_recall", "unjustified_no_pct", "macro_f1"):
        row(f"PM-{nm}-{m}", f"PartialMix TEST {k}: {m}", "v3_heldout.json", pm + [k, m], "code/evaluation/v3_heldout.py", CONF, GP + " V3P")
    if nm.startswith("B1c-") and nm != "B1c-bin":
        for m in ("delta", "ci95", "p_one_sided"): row(f"PM-{nm}-vsV3-{m}", f"PartialMix V3 minus {k}: {m}", "v3_heldout.json", pm + [k, "vs_v3", m], "code/evaluation/v3_heldout.py", CONF, GP + " V3P")
for k, nm in (("GROUND-ONTO V3", "V3"), ("B0", "B0"), ("B1 (rules in context)", "B1"), ("B1-c (compiled definition in context)", "B1c"), ("B2-32B-CoT (independently tuned)", "B2cot-ind"),
              ("B2-32B-CoT (controlled: V3 band and evaluator)", "B2cot-ctl"), ("Direct CoT 7B (subset)", "DirectCoT")):
    for m in ("acc", "delta", "ci95", "p_one_sided"):
        if nm == "V3" and m != "acc": continue
        row(f"BV-{nm}-{m}", f"Bool-V3 TEST {k}: {m}", "v3_heldout.json", ["Bool-V3", "methods", k, m], "code/evaluation/v3_heldout.py",
            CONF if nm in ("V3", "B1c") else "descriptive (pre-registered, no test)", GP + {"B2cot-ind": " V3Tb", "B2cot-ctl": " V3Tb", "DirectCoT": " V3Db"}.get(nm, " V3Bb"))
row("BV-formulas-B2cot", "Bool-V3 TEST concepts with an exactly equivalent B2-32B-CoT formula", "v3_heldout.json", ["Bool-V3", "formula_correct_test", "B2-32B-CoT"], "code/evaluation/v3_heldout.py", "descriptive", "V3Tb")
for s in ("exhaustive", "prevalence", "random", "proof"):
    row(f"AQ3-{s}", f"Bool-V3 TEST mean leaf queries, {s}", "v3_heldout.json", ["acquisition_Bool-V3", s, "mean_queries"], "code/evaluation/v3_heldout.py", CONF, GP)
    row(f"AQ3-{s}-agree", f"Bool-V3 TEST agreement with full evidence, {s}", "v3_heldout.json", ["acquisition_Bool-V3", s, "agree_with_full_evidence"], "code/evaluation/v3_heldout.py", CONF, GP)
for m in ("mean", "ci95_images", "p_one_sided", "questions_fewer", "questions_more"):
    row(f"AQ3-saving-{m}", f"Bool-V3 proof-guided saving vs prevalence: {m}", "v3_heldout.json", ["acquisition_Bool-V3", "saving_proof_vs_prevalence", m], "code/evaluation/v3_heldout.py", CONF, GP)
for k in g(H3, ["preregistered", "holm_p"]) or {}: row(f"HOLM-{k.split(':')[0]}", f"Holm-adjusted one-sided p: {k}", "v3_heldout.json", ["preregistered", "holm_p", k], "code/evaluation/v3_heldout.py", CONF)
for k in ("PartialMix_status_hybrid", "PartialMix_crisp", "PartialMix_mllm_only"): row(f"PH-{k}", f"{k} three-state accuracy", "v3_posthoc.json", [k, "acc3"], "code/evaluation/v3_posthoc.py", PHS)
for k in ("BoolV3_crisp", "BoolV3_mllm_only", "BoolV3_kleene"): row(f"PH-{k}", f"{k} accuracy", "v3_posthoc.json", [k, "acc"], "code/evaluation/v3_posthoc.py", PHS)
for b in ("PartialMix", "Bool-V3"):
    for m in ("n", "verified", "answers_error", "gen_ms_median", "ver_ms_median", "ver_ms_p95", "mean_witness"):
        row(f"CERT3-{b}-{m}", f"certificates on {b} TEST: {m}", "v3_posthoc.json", ["certificates_V3_TEST", b, m], "code/evaluation/v3_posthoc.py", PHS)
for t in sorted(g(PH, ["BoolV3_per_template"]) or {}):
    for m in ("v3", "b1c", "b2cot", "b2cot_correct_formulas"): row(f"TPL-{t}-{m}", f"Bool-V3 template {t}: {m}", "v3_posthoc.json", ["BoolV3_per_template", t, m], "code/evaluation/v3_posthoc.py", PHS)
for b in CM:
    if not isinstance(CM[b], dict): continue
    for c in CM[b].get("compilers", {}):
        for m in ("formulas_correct_test", "acc_independent", "acc_controlled", "controlled_delta_ref_minus", "controlled_ci_twoway", "selected_band_independent"):
            if c == "reference" and m.startswith("controlled_"): continue
            row(f"CM-{b}-{c}-{m}", f"{b} {c}: {m}", "v3_compiler_matched.json", [b, "compilers", c, m], "code/evaluation/v3_compiler_matched.py", PR)
for b in CE:
    if isinstance(CE[b], dict):
        for m in ("n", "verified", "tamper_decision_detected", "tamper_score_detected", "tamper_ontology_detected", "gen_ms_median", "ver_ms_median", "mean_witness"):
            row(f"CERT-{b}-{m}", f"certificates {b}: {m}", "v3_certificates.json", [b, m], "code/evaluation/v3_certificates.py", PR if b in ("Retail-CLOSED", "Retail-OPEN", "Bool-V2") else "historical")
for b in EC:
    if isinstance(EC[b], dict):
        for m in ("n", "n_v3_ne_v2", "v3_ne_ref", "max_undetermined", "kleene_ne_v3"):
            row(f"EX-{b}-{m}", f"exact evaluator compatibility {b}: {m}", "v3_exact_compat.json", [b, m], "code/evaluation/v3_exact_compat.py", "historical / post-review")
for i, t in enumerate(RV.get("transitions", [])):
    if "answers_changed" in t:
        for m in ("answers_changed", "new_leaf_queries_per_image", "stale_certificates_detected", "unchanged_certificates_still_valid", "incremental_equals_full"):
            row(f"RV-{t['from']}-{t['to']}-{m}", f"real version {t['from']}->{t['to']}: {m}", "v3_real_versions.json", ["transitions", i, m], "code/evaluation/v3_real_versions.py", PR)
for b in ("o1-Bool", "Bool-V2", "Retail-CLOSED"):
    for s in ("exhaustive", "prevalence", "random", "proof"):
        row(f"AQ-{b}-{s}", f"{b} mean leaf queries, {s} (exploratory)", "v3_acquisition.json", [b, "strategies", s, "mean_queries"], "code/evaluation/v3_acquisition.py", PR if b != "o1-Bool" else "historical")
for k in (OF.get("Retail-OPEN") or {}):
    row(f"RO-{k[:30]}", f"Retail-OPEN {k}: open accuracy", "v3_open_and_failures.json", ["Retail-OPEN", k, "open_acc"], "code/evaluation/v3_open_and_failures.py", PR)
for k in (CO.get("summary_seconds") or {}):
    for m in ("median", "p95"): row(f"COST-{k}-{m}", f"cost {k}: {m}", "COST_V3.json", ["summary_seconds", k, m], "scripts/vnext/oc_v3_cost.py", "measured (V2 fresh DEV images)", "V3COSTc")
P2 = J(f"{T}/v3_posthoc2.json"); P3 = J(f"{T}/v3_posthoc3.json"); PH2 = "post-hoc round 2 (after internal review; exploratory)"
def row2(rid, desc, d, path, script, runs=""):
    v = g(d, path); R.append({"id": rid, "description": desc, "value": json.dumps(v) if not isinstance(v, (int, float, str)) else v, "source": script.split("/")[-1].replace(".py", ".json") if "posthoc" in script else script,
                              "json_path": "/".join(map(str, path)), "script": script, "status": PH2, "gpu_runs": runs})
if P2:
    row2("WMC-BoolV3-acc", "Bool-V3 probabilistic logic (WMC) accuracy", P2, ["BoolV3_WMC", "acc"], "code/evaluation/v3_posthoc2.py")
    row2("WMC-BoolV3-delta", "Bool-V3 V3 minus WMC", P2, ["BoolV3_WMC", "vs_v3", "delta"], "code/evaluation/v3_posthoc2.py")
    row2("WMC-PM-acc3", "PartialMix WMC three-state accuracy", P2, ["PartialMix_WMC", "acc3"], "code/evaluation/v3_posthoc2.py")
    row2("WMC-PM-delta", "PartialMix V3 minus WMC", P2, ["PartialMix_WMC", "vs_v3", "delta"], "code/evaluation/v3_posthoc2.py")
    for s_ in ("prevalence", "uncertainty", "eig", "proof"): row2(f"AQ3b-{s_}", f"Bool-V3 mean queries {s_}", P2, ["acquisition_BoolV3_baselines", s_, "mean_queries"], "code/evaluation/v3_posthoc2.py")
    row2("FB-PM", "PartialMix proof-guided fallback questions", P2, ["PartialMix_proof_fallback", "questions_with_fallback"], "code/evaluation/v3_posthoc2.py")
for k, v in P3.items():
    if k == "status": continue
    for kk, r in v.items():
        if isinstance(r, dict):
            m = "acc3" if k.startswith("PartialMix") else "acc"
            row2(f"{k}-{kk}-{m}", f"{k} [{kk}] {m}", P3, [k, kk, m], "code/evaluation/v3_posthoc3.py", {"vl7b": "V3R7", "32b": "V3R32"}.get(k.split("_")[-1], "V3Bv32/V3Pv32"))
            row2(f"{k}-{kk}-delta", f"{k} [{kk}] V3 minus baseline", P3, [k, kk, "vs_v3", "delta"], "code/evaluation/v3_posthoc3.py")
P4 = J(f"{T}/v3_posthoc4.json"); P5 = J(f"{T}/v3_posthoc5.json"); PH3 = "post-hoc round 3 (after second internal review; exploratory)"
def row3(rid, desc, d, path, script, runs=""):
    v = g(d, path); R.append({"id": rid, "description": desc, "value": json.dumps(v) if not isinstance(v, (int, float, str)) else v, "source": script.split("/")[-1].replace(".py", ".json"),
                              "json_path": "/".join(map(str, path)), "script": script, "status": PH3, "gpu_runs": runs})
for k, m in (("PartialMix_unrestricted_band", "acc3"), ("BoolV3_unrestricted_band", "acc"), ("PartialMix_hybrid", "acc3"), ("BoolV3_hybrid", "acc")):
    row3(f"P4-{k}", f"{k} {m}", P4, [k, m], "code/evaluation/v3_posthoc4.py"); row3(f"P4-{k}-delta", f"{k} V3 minus variant", P4, [k, "vs_v3", "delta"], "code/evaluation/v3_posthoc4.py")
for b in ("PartialMix", "Bool-V3"):
    for m in ("verified", "decision_yesno_detected", "decision_unknown_detected", "score_detected", "ontology_detected"): row3(f"TAMP3-{b}-{m}", f"V3 TEST tamper {b}: {m}", P4, ["tamper_V3_TEST", b, m], "code/evaluation/v3_posthoc4.py")
row3("COT-PM-acc3", "PartialMix reasoning-only 32B CoT three-state accuracy", P5, ["PartialMix_reasoning_cot_32b", "acc3"], "code/evaluation/v3_posthoc5.py", "V3Rcot")
row3("COT-PM-v3", "PartialMix V3 on the same questions", P5, ["PartialMix_reasoning_cot_32b", "v3_same_questions"], "code/evaluation/v3_posthoc5.py", "V3Rcot")
row3("COT-BV-acc", "Bool-V3 reasoning-only 32B CoT accuracy", P5, ["BoolV3_reasoning_cot_32b", "acc"], "code/evaluation/v3_posthoc5.py", "V3Rcot")
row3("COT-BV-v3", "Bool-V3 V3 on the same questions", P5, ["BoolV3_reasoning_cot_32b", "v3_same_questions"], "code/evaluation/v3_posthoc5.py", "V3Rcot")
for k in ("B0", "B1", "B1-c"):
    for t in ("original", "misleading"): row3(f"MISL-{k}-{t}", f"Bool-V3 {k} accuracy, {t} names", P5, ["BoolV3_misleading", f"{k} {t}", "acc"], "code/evaluation/v3_posthoc5.py", "V3Bmisl" if t == "misleading" else "V3Bb")
row3("MISL-V3-identical", "GROUND-ONTO V3 formulas identical after renaming", P5, ["BoolV3_misleading", "v3_formulas_identical_after_renaming"], "code/evaluation/v3_posthoc5.py")
with open(V3 + "/V3_RESULTS_REGISTRY.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
print(len(R), "rows;", sum(r["value"] in (None, "null") for r in R), "missing")
