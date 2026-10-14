"""V3 Phase 5.1 and Phase 10 on the V2 fresh data (Retail, Bool-V2): POST-REVIEW analyses on inspected data, not confirmatory.

Phase 5.1 — Retail-OPEN controls (identical questions; every category is partial, so gold is YES if a member is present, else UNKNOWN):
  V3 exact (open ontology) | V3 forced closed answer with NO read as UNKNOWN | B1-c forced | B1-c with NO read as UNKNOWN |
  B1-c with confidence abstention at V3's open coverage | always UNKNOWN unless YES (=the previous two families) — and risk-coverage curves
  (B1-c by margin distance from its DEV threshold; V3 by widening its band around the DEV band; descriptive).
Phase 10 — error taxonomy for the V3 pipeline and the compiler baselines on Retail-CLOSED and Bool-V2 (forced answers, V2 DEV bands):
  ontology-interpretation error (the compiled formula is not equivalent to the reference), evidence error (some leaf decision of the formula
  disagrees with the exhaustive label and the oracle-evidence answer is correct), decision-policy error (an UNKNOWN resolved by the U-policy into
  the wrong forced answer although no determinate leaf decision is wrong), coverage failure (required evidence missing), verification failure
  (certificate rejected), unsupported input (REJECTED), operational failure (solver limit / truncation / runtime error).
Writes GROUND_V3/results/TABLE_DATA/v3_open_and_failures.json."""
import json, os, sys, collections
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula, eval3
from ground_onto.exact_sat import equivalent
from ground_onto.certificate import make_certificate, verify
from ground_onto.semantics import T, F, U
src = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(src[:src.index("# ---------------- generic evaluation of one benchmark")], H)
exec(src[src.index("def _leaves_of"):src.index('run("Retail-CLOSED"')], H)
P = H["p"]; LEAVES = H["LEAVES"]; OV = H["OV"]; GOLD = H["GOLD"]; fit_tau = H["fit_tau"]
hj = json.load(open(V2 + "/results/TABLE_DATA/heldout.json"))
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def DEC(i, lo, hi): return {c: (T if P(i, c) > hi else F if P(i, c) <= lo else U) for c in LEAVES}
ld = lambda sfx, sp: [q for q in (json.loads(l) for l in open(f"{OV}/{sp}_user{sfx}.jsonl")) if q["image_id"] in H["READY"]]
OUT = {"status": "post-review analyses on V2 fresh data (inspected); not confirmatory"}
# ---------------- Phase 5.1 ----------------
Uo = json.load(open(f"{OV}/user_ontology_retail_2021.json")); band = hj["Retail-CLOSED"]["v2_rule"]; lo, hi, pol = band["lo"], band["hi"], band["u_policy"]
Cc = Compiler(tb(Uo), LEAVES)
Co = Compiler({k: {"rules": [{"type": "union", "of": v["rules"][0]["of"] + [f"unmapped product types of {k}"]}]} for k, v in Uo.items()}, LEAVES)
qd, qt = ld("_retail_2021", "dev"), ld("_retail_2021", "test"); g_open = ["YES" if q["gold"] else "UNKNOWN" for q in qt]
BL = {sp: {(r["image_id"], r["category"]): r for r in map(json.loads, open(f"{OV}/baselines_{sp}_user_retail_2021.jsonl"))} for sp in ("dev", "test")}
K = lambda q: (q["image_id"], q["category"]); tau = fit_tau([BL["dev"][K(q)]["m_B1_compiled"] for q in qd], [q["gold"] for q in qd])
mt = np.array([BL["test"][K(q)]["m_B1_compiled"] for q in qt]); b1c = ["YES" if m > tau else "NO" for m in mt]
v3o = [decide(Co, q["category"], DEC(q["image_id"], lo, hi))[0] for q in qt]
v3c = [decide(Cc, q["category"], DEC(q["image_id"], lo, hi))[0] for q in qt]; v3f = ["YES" if (a == "YES" or (a == "UNKNOWN" and pol == "YES")) else "NO" for a in v3c]
cov = np.mean([a != "UNKNOWN" for a in v3o]); keep = set(np.argsort(-np.abs(mt - tau))[:int(round(cov * len(qt)))])
def m_open(pred):
    n = len(pred); yes = [a == "YES" for a in pred]
    return {"open_acc": 100 * np.mean([a == b for a, b in zip(pred, g_open)]), "unjustified_no_pct": 100 * np.mean([a == "NO" for a in pred]),
            "unknown_freq": 100 * np.mean([a == "UNKNOWN" for a in pred]), "yes_precision": 100 * np.mean([b == "YES" for a, b in zip(pred, g_open) if a == "YES"]) if any(yes) else None,
            "yes_recall": 100 * np.mean([a == "YES" for a, b in zip(pred, g_open) if b == "YES"])}
ROWS = {"GROUND-ONTO V3 exact (open ontology)": v3o, "GROUND-ONTO V3 forced closed answer, NO read as UNKNOWN": ["YES" if a == "YES" else "UNKNOWN" for a in v3f],
        "B1-c forced": b1c, "B1-c, NO read as UNKNOWN": ["YES" if a == "YES" else "UNKNOWN" for a in b1c],
        "B1-c confidence abstention at V3 open coverage": [b1c[i] if i in keep else "UNKNOWN" for i in range(len(qt))]}
OUT["Retail-OPEN"] = {k: m_open(v) for k, v in ROWS.items()}
# risk-coverage (descriptive): B1-c abstaining on closest-to-threshold; V3 (closed reading) widening the band symmetrically around the DEV band
gc = np.array([q["gold"] for q in qt]); rc_b1c = []; order = np.argsort(-np.abs(mt - tau))
for fr in (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5):
    k = order[:int(round(fr * len(qt)))]; rc_b1c.append({"coverage": 100 * fr, "selective_acc": 100 * float(np.mean((mt[k] > tau) == gc[k]))})
rc_v3 = []
for w in (0.0, 0.05, 0.1, 0.2, 0.3):
    l2, h2 = max(0.0, lo - w), min(1.0, hi + w); a_ = [decide(Cc, q["category"], DEC(q["image_id"], l2, h2))[0] for q in qt]; det = [i for i, a in enumerate(a_) if a != "UNKNOWN"]
    rc_v3.append({"band": [l2, h2], "coverage": 100 * len(det) / len(qt), "selective_acc": 100 * float(np.mean([(a_[i] == "YES") == gc[i] for i in det])) if det else None})
OUT["Retail-CLOSED_risk_coverage"] = {"B1-c (abstain closest to threshold)": rc_b1c, "GROUND-ONTO V3 (band widened around DEV band)": rc_v3}
# ---------------- Phase 10 ----------------
def taxonomy(name, Uo, sfx, bmode):
    band = hj[name]["v2_rule"]; lo, hi, pol = band["lo"], band["hi"], band["u_policy"]; C = Compiler(tb(Uo), LEAVES); qt = ld(sfx, "test")
    comps = {"GROUND-ONTO V3 (reference compiler)": {q["category"]: concept_formula(C, q["category"]) for q in qt}}
    for tag, suf in (("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
        pth = f"{OV}/llm_compiled{sfx}{suf}.json" if not bmode else f"{OV}/llm_compiled_boolv2{suf}.json"; Cj = json.load(open(pth))
        if os.path.exists(pth.replace(".json", "_retry.json")): Cj.update(json.load(open(pth.replace(".json", "_retry.json"))))
        comps[tag] = {k[5:]: (H["parse_robust"](v["raw"]) if bmode else ({"or": [{"leaf": c} for c in v["members"]]} if v["members"] else None)) for k, v in Cj.items() if k.startswith("user:")}
    R = {}
    for tag, forms in comps.items():
        cnt = collections.Counter(); n = 0
        for q in qt:
            n += 1; f = forms.get(q["category"]); ref = concept_formula(C, q["category"])
            dec = DEC(q["image_id"], lo, hi); oracle = {c: (T if c in GOLD[q["image_id"]] else F) for c in LEAVES}
            try: a = eval3(f, dec, "exact") if f is not None else F
            except Exception: cnt["operational failure"] += 1; continue
            forced = (a == T) or (a == U and pol == "YES")
            if forced == q["gold"]: continue
            if f is None: cnt["ontology-interpretation error (no parsable compilation)"] += 1; continue
            if not equivalent(f, ref): cnt["ontology-interpretation error (wrong formula)"] += 1; continue
            wrong_leaf = any(dec[c] != U and dec[c] != oracle[c] for c in H["_leaves_of"](f))
            if wrong_leaf: cnt["evidence error"] += 1
            elif a == U: cnt["decision-policy error (UNKNOWN resolved wrongly)"] += 1
            else: cnt["other"] += 1
        R[tag] = {"n": n, "errors": dict(cnt), "error_rate_pct": 100 * sum(cnt.values()) / n}
    # verification failures and operational failures for the V3 pipeline on the same questions
    vf = op = 0
    for q in qt:
        dec = DEC(q["image_id"], lo, hi); sc = {c: P(q["image_id"], c) for c in LEAVES}; cert = make_certificate(C, q["category"], dec, scores=sc, band=(lo, hi))
        op += cert["answer"] == "ERROR"; vf += not verify(cert, tb(Uo), LEAVES, dec, scores=sc, band=(lo, hi))
    R["GROUND-ONTO V3 (reference compiler)"].update({"verification_failures": vf, "operational_failures": op, "unsupported_inputs": sum(C.R[k].status == "rejected" for k in C.R),
                                                    "coverage_failures": 0})
    return R
OUT["error_taxonomy"] = {"Retail-CLOSED": taxonomy("Retail-CLOSED", Uo, "_retail_2021", False),
                         "Bool-V2": taxonomy("Bool-V2", json.load(open(f"{OV}/user_ontology_boolv2.json")), "_boolv2", True)}
for b, R in OUT["error_taxonomy"].items(): print(b, {k: (v["errors"], round(v["error_rate_pct"], 2)) for k, v in R.items()})
print("Retail-OPEN", {k: (round(v["open_acc"], 1), round(v["unjustified_no_pct"], 1)) for k, v in OUT["Retail-OPEN"].items()})
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_open_and_failures.json", "w"), indent=1, default=float)
