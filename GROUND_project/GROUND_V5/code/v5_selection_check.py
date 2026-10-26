"""Post-review check of the member-selection rule actually executed by the locked confirmatory script versus the rule described in the protocol.
The locked v5_confirmatory.py re-sorts the family by FULL-DEV accuracy (ties -> family order, then name), whereas V5_CONFIRMATORY_PROTOCOL.md
describes pooled 5-fold cross-validated accuracy (ties within 0.1 pt -> family order). Both quantities are in the recorded result file, so the
member each rule deploys and its TEST accuracy (from the recorded own-variant rows) are read off without re-running anything. Also recomputes
the deployed Bool-V5 certified tier's mean nominal risk bound (not stored by the locked script) with the same code path.
Usage: python3 v5_selection_check.py  -> GROUND_V5/results/v5_selection_check.json"""
import json, sys, numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json")); from ground_v5.family import family_rank
def rank(n): return family_rank(CFG, n)
OUT = {"status": "post-review check; nothing re-selected or re-run", "executed_rule": "full-DEV accuracy, ties by family order then name (v5_confirmatory.py: order = sorted(CAND, key=(-dev_acc, family_rank, name)))",
       "described_rule": "pooled 5-fold CV accuracy, ties within select_tolerance_pts by family order (V5_CONFIRMATORY_PROTOCOL.md; family.py _cv_select)", "files": {}}
for fn, tag in (("v5_confirmatory.json", "stage_B"), ("v5_confirmatory_v3.json", "stage_A_posthoc")):
    d = json.load(open(f"{V5}/results/{fn}")); OUT["files"][tag] = {}
    for b, key in (("PartialMix-V5", "dev_acc3"), ("Bool-V5", "dev_acc")):
        rows = d[b]["dev_selection"]; dep = d[b]["selected"]["member"]
        ex = sorted(rows, key=lambda r: (-round(r[key], 12), rank(r["member"]), r["member"]))[0]["member"]
        best = max(r["op"]["cv_acc"] for r in rows); tol = CFG.get("select_tolerance_pts", 0.0)
        close = [r["member"] for r in rows if r["op"]["cv_acc"] >= best - tol - 1e-9]; cv_member = sorted(close, key=lambda m: (rank(m), m))[0]
        acc = lambda m: d[b]["methods"]["GROUND-ONTO V5" if m == dep else f"own variant: {m}"]
        a_dep, a_cv = acc(dep), acc(cv_member); ak = "acc3" if key == "dev_acc3" else "acc"
        OUT["files"][tag][b] = {"deployed": dep, "executed_rule_member": ex, "executed_matches_deployed": ex == dep, "cv_rule_member": cv_member, "cv_rule_ties_within_tol": sorted(close, key=lambda m: (rank(m), m)),
            "deployed_test_acc": a_dep[ak], "cv_rule_test_acc": a_cv[ak], "deployed_minus_cv_rule": a_cv.get("delta"), "ci95": a_cv.get("ci95"), "p_one_sided": a_cv.get("p_one_sided"),
            "deployed_cv_acc": next(r["op"]["cv_acc"] for r in rows if r["member"] == dep), "best_cv_acc": best, "deployed_full_dev_acc": next(r[key] for r in rows if r["member"] == dep)}
        print(tag, b, "deployed", dep, "| executed rule ->", ex, "| CV rule ->", cv_member, f"test {a_dep[ak]:.2f} vs {a_cv[ak]:.2f}", a_cv.get("delta"), a_cv.get("ci95"))
# deployed Bool-V5 tier: mean nominal bound |leaves(f)|*alpha over certified answers, same code path as the locked script
from ground_v5.decide import GroundV5, leaves_of
from ground_v5.family import Family
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula
from ground_onto.semantics import T, F, U
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; OV = f"{W}/ontocontrol/v5"
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}; exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H); LEAVES, GOLD = H["LEAVES"], H["GOLD"]
P = {int(i): v for i, v in json.load(open(f"{OV}/calib/v5_A5.json")).items()}; J = json.load(open(f"{OV}/images.json")); DEV = [i for i in J["dev"] if i in P]
tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
cal_s = np.array([P[i][c] for i in DEV for c in LEAVES]); cal_y = np.array([int(c in GOLD[i]) for i in DEV for c in LEAVES]); cal_g = np.array([c for i in DEV for c in LEAVES])
SYS = GroundV5({"agg": "product", "a": 0.5, "b": 0.5, "t": 0.5, "alpha": CFG["alpha"], "tier_policy": "credal_first"}); SYS.fit_crc(cal_s, cal_y, cal_g, LEAVES)
d = json.load(open(f"{V5}/results/v5_confirmatory.json")); BV = json.load(open(f"{OV}/user_ontology_boolv3.json")); C = Compiler(tb(BV), LEAVES)
qd = [q for q in map(json.loads, open(f"{OV}/dev_user_boolv3.jsonl")) if q["image_id"] in P]; qt = [q for q in map(json.loads, open(f"{OV}/test_user_boolv3.jsonl")) if q["image_id"] in P]
REF = {q["category"]: concept_formula(C, q["category"]) for q in qd + qt}; fam = Family(CFG, lambda i, c: P[i][c], REF, LEAVES); BC, _, _, _ = fam.select_forced(qd, DEV)
sel = d["Bool-V5"]["selected"]["member"]; pb = np.asarray(BC[sel][2](qt), bool); A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
cert = []
for q, a in zip(qt, pb):
    f = REF[q["category"]]; v = eval3(f, SYS.crc_decisions({c: P[q["image_id"]][c] for c in leaves_of(f)}), "exact"); cert.append(v != U and A3[v] == ("YES" if a else "NO"))
bound = [min(1.0, len(leaves_of(REF[q["category"]])) * CFG["alpha"]) for q, c_ in zip(qt, cert) if c_]
OUT["bool_v5_deployed_tier"] = {"member": sel, "certified_share_recomputed": 100 * float(np.mean(cert)), "certified_share_recorded": d["Bool-V5"]["methods"]["GROUND-ONTO V5"]["certified_share"], "risk_bound_mean": float(np.mean(bound)), "risk_bound_min": float(min(bound)), "risk_bound_max": float(max(bound))}
print("Bool-V5 deployed tier bound", OUT["bool_v5_deployed_tier"])
json.dump(OUT, open(f"{V5}/results/v5_selection_check.json", "w"), indent=1); print("wrote v5_selection_check.json")
