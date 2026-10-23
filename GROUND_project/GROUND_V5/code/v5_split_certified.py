"""Exploratory (post-hoc, after the confirmatory run): certified tier with DISJOINT development data for the calibrator and the conformal
thresholds. The deployed tier fits the A5 calibrator and the per-leaf CRC thresholds on the same Stage-B DEV leaf instances, so the
exchangeability assumption of the certified-answer bound holds only approximately. Here the DEV images are split by a fixed hash into half A
(calibrator fit, v5_evidence.py recipe) and half B (conformal thresholds at alpha, on half-A probabilities); the decision family is then
re-selected by the locked cross-validation on all DEV questions with the half-A probabilities, and TEST is scored once.
Usage: python3 v5_split_certified.py  -> GROUND_V5/results/v5_split_certified.json"""
import json, os, sys, hashlib, collections
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import GroundV5, Agg, leaves_of
from ground_v5.family import Family, metrics3
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula
from ground_onto.semantics import T, F, U
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; OV = f"{W}/ontocontrol/v5"; CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json"))
# --- calibrator recipe of v5_evidence.py with DEVr restricted to half A (same code, executed with SET=v5) ---
src = open(f"{V5}/code/v5_evidence.py").read(); sys.argv = ["v5_evidence.py", "v5"]; G = {"__name__": "v5_split"}
exec(src[:src.index("OUT = {\"set\"")], G)
LEAVES, GOLD, DEV, TEST, FEAT = G["LEAVES"], G["GOLD"], G["DEVr"], G["TESTr"], G["FEAT"]
half = lambda i: int(hashlib.sha1(f"v5split|{i}".encode()).hexdigest(), 16) % 2
A = [i for i in DEV if half(i) == 0]; B = [i for i in DEV if half(i) == 1]
G["DEVr"] = A; pv, info = G["fit"](FEAT["A5"])          # calibrator on half A only
P = {i: {c: pv(i, c) for c in LEAVES} for i in DEV + TEST}
def p(i, c): return P[i][c]
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
ld = lambda sp, sfx: [q for q in map(json.loads, open(f"{OV}/{sp}_user_{sfx}.jsonl")) if q["image_id"] in P]
# conformal thresholds on half B only (leaf instances of half-B images, half-A probabilities)
cal_s = np.array([P[i][c] for i in B for c in LEAVES]); cal_y = np.array([int(c in GOLD[i]) for i in B for c in LEAVES]); cal_g = np.array([c for i in B for c in LEAVES])
SYS = GroundV5({"agg": "product", "a": 0.5, "b": 0.5, "t": 0.5, "alpha": CFG["alpha"], "tier_policy": "credal_first"}); SYS.fit_crc(cal_s, cal_y, cal_g, LEAVES)
def certified(f, i, ans): v = eval3(f, SYS.crc_decisions({c: P[i][c] for c in leaves_of(f)}), "exact"); return v != U and A3[v] == ans
DEP = json.load(open(f"{V5}/results/v5_confirmatory.json"))
OUT = {"status": "exploratory, post-hoc (after the confirmatory run); not pre-registered", "split": {"dev_images": len(DEV), "half_A_calibrator": len(A), "half_B_conformal": len(B), "hash": "sha1('v5split|<image_id>') % 2"},
       "calibrator_fit": {"pooled": info["pooled"], "n_leaf_offsets": info["n_leaf_offsets"]}, "alpha": CFG["alpha"], "benchmarks": {}}
for bench, sfx, mode in (("PartialMix-V5", "partialmix", "three"), ("Bool-V5", "boolv3", "forced")):
    Uo = json.load(open(f"{OV}/user_ontology_{sfx}.json")); C = Compiler(tb(Uo), LEAVES); qd, qt = ld("dev", sfx), ld("test", sfx)
    FORMS = {q["category"]: concept_formula(C, q["category"]) for q in qd + qt}; fam = Family(CFG, p, FORMS, LEAVES)
    if mode == "three":
        CAND, order, _, _ = fam.select_three(qd, DEV); sel = order[0]; pred = list(CAND[sel][2](qt)); ok = np.array([a == q["gold3"] for a, q in zip(pred, qt)], float)
        ans = pred; m = metrics3(pred, qt)
    else:
        CAND, order, _, _ = fam.select_forced(qd, DEV); sel = order[0]; pr = np.asarray(CAND[sel][2](qt), bool); ok = (pr == np.array([q["gold"] for q in qt])).astype(float)
        ans = ["YES" if x else "NO" for x in pr]; m = {"acc": 100 * float(ok.mean())}
    cert = [certified(FORMS[q["category"]], q["image_id"], a) for q, a in zip(qt, ans)]
    bound = [min(1.0, len(leaves_of(FORMS[q["category"]])) * CFG["alpha"]) for q, c_ in zip(qt, cert) if c_]
    dep = DEP[bench]["methods"]["GROUND-ONTO V5"]
    OUT["benchmarks"][bench] = {"n_test": len(qt), "selected": {"member": sel, "op": CAND[sel][1]}, "split_tier": {**m, "certified_share": 100 * float(np.mean(cert)), "certified_acc": 100 * float(np.mean([o for o, c_ in zip(ok, cert) if c_])) if any(cert) else None,
                               "certified_error": 100 * (1 - float(np.mean([o for o, c_ in zip(ok, cert) if c_]))) if any(cert) else None, "risk_bound_mean": float(np.mean(bound)) if bound else None},
                               "deployed_shared_dev": {"member": DEP[bench]["selected"]["member"], "acc": dep.get("acc3", dep.get("acc")), "certified_share": dep["certified_share"], "certified_acc": dep["certified_acc"], "risk_bound_mean": dep.get("risk_bound_mean")}}
    print(bench, "split-tier", sel, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in OUT["benchmarks"][bench]["split_tier"].items()}, "| deployed", OUT["benchmarks"][bench]["deployed_shared_dev"])
json.dump(OUT, open(f"{V5}/results/v5_split_certified.json", "w"), indent=1); print("wrote v5_split_certified.json")
