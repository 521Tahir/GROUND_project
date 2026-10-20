"""Selective second source (exploratory; CPU, calibration tables). The two-source pipeline's per-image cost is dominated by the detector pass
(OWLv2-large on the image and four tiles, Grounding-DINO). V3 (Table 24) showed that calling the detector only for images whose MLLM-only
evidence is near the threshold keeps accuracy. V5 version: two evidence tables (MLLM-only calibrator; A5 two-source), each with its own
cross-validated family member selected on DEV; a question is answered from the MLLM-only member when its lower/upper value is at least delta
away from that member's thresholds on every side that matters (forced: |midpoint - t| >= delta), otherwise the detectors are run and the
A5 member answers. delta is swept; for each delta we report TEST accuracy, detector usage (share of images for which at least one question
triggered the detectors) and the DEV accuracy; the deployed delta is the smallest whose DEV accuracy is within 0.1 point of the A5 member's.
Usage: python3 v5_selective.py <set: v3|v5> [results prefix]  -> GROUND_V5/results/v5_selective_<set>.json"""
import json, os, sys, collections
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import Agg, bounds, three_state, forced, leaves_of
from ground_v5.family import Family
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula, eval3
from ground_onto.semantics import T, F, U
SET = sys.argv[1]; W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z/ontocontrol"; OV = f"{W}/{SET}"; CAL = f"{W}/v5/calib/{SET}"
CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json")); A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}; exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H); LEAVES = H["LEAVES"]
J = json.load(open(f"{OV}/images.json")); DEV, TEST = J["dev"], J["test"]
PA = {int(i): v for i, v in json.load(open(f"{CAL}_A5.json")).items()}; PM = {int(i): v for i, v in json.load(open(f"{CAL}_MLLM.json")).items()}
tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def ld(sp, sfx): return [json.loads(l) for l in open(f"{OV}/{sp}_user_{sfx}.jsonl")]
DELTAS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
OUT = {"set": SET, "deltas": DELTAS, "benchmarks": {}}
def member_pred(C, name, qs, mode):
    return C[name][2](qs)
def margins(C, name, qs, mode):
    """distance of each question's value to the member's decision boundary (inf for band/crisp members: their decisions are already three-valued)."""
    op = C[name][1]
    if "agg" not in op: return [float("inf")] * len(qs)
    agg = Agg(op["agg"]["kind"], op["agg"]["L"]); out = []
    for q, f in ((q, FORMS[q["category"]]) for q in qs):
        lo, hi = bounds(f, {c: PCUR[q["image_id"]][c] for c in leaves_of(f)}, agg)
        if mode == "three":
            a, b = op["a"], op["b"]; ans = three_state(lo, hi, a, b)
            out.append(lo - a if ans == "YES" else (b - hi if ans == "NO" else min(a - lo, hi - b) if hi > b else a - lo))
        else: out.append(abs((lo + hi) / 2 - op["t"]))
    return out
for bench, sfx, mode in (("PartialMix", "partialmix", "three"), ("Bool", "boolv3", "forced")):
    Uo = json.load(open(f"{OV}/user_ontology_{sfx}.json")); C_ = Compiler(tb(Uo), LEAVES); qd, qt = ld("dev", sfx), ld("test", sfx)
    FORMS = {q["category"]: concept_formula(C_, q["category"]) for q in qd + qt}
    R = {}
    for tag, P in (("A5", PA), ("MLLM", PM)):
        PCUR = P; fam = Family(CFG, lambda i, c, P=P: P[i][c], FORMS, LEAVES)   # bind P now (late-binding closure bug otherwise)
        C, order, _, _ = fam.select_three(qd, DEV) if mode == "three" else fam.select_forced(qd, DEV)
        R[tag] = {"C": C, "sel": order[0]}
    gold = (lambda a, q: a == q["gold3"]) if mode == "three" else (lambda a, q: bool(a) == q["gold"])
    res = {"A5_member": R["A5"]["sel"], "MLLM_member": R["MLLM"]["sel"], "curve": []}
    for split, qs, imgs in (("dev", qd, DEV), ("test", qt, TEST)):
        PCUR = PA; pa = list(member_pred(R["A5"]["C"], R["A5"]["sel"], qs, mode)); PCUR = PM; pm = list(member_pred(R["MLLM"]["C"], R["MLLM"]["sel"], qs, mode)); mg = margins(R["MLLM"]["C"], R["MLLM"]["sel"], qs, mode)
        acc_a = float(np.mean([gold(a, q) for a, q in zip(pa, qs)])); acc_m = float(np.mean([gold(a, q) for a, q in zip(pm, qs)]))
        res[f"{split}_acc_A5"] = 100 * acc_a; res[f"{split}_acc_MLLM"] = 100 * acc_m
        for d in DELTAS:
            use = [m < d for m in mg]; pred = [a if u else m_ for u, a, m_ in zip(use, pa, pm)]
            det_imgs = {q["image_id"] for q, u in zip(qs, use) if u}
            res["curve"].append({"split": split, "delta": d, "acc": 100 * float(np.mean([gold(a, q) for a, q in zip(pred, qs)])), "detector_questions_pct": 100 * float(np.mean(use)), "detector_images_pct": 100 * len(det_imgs) / len(set(q["image_id"] for q in qs))})
    dev = [c for c in res["curve"] if c["split"] == "dev"]; ok = [c for c in dev if c["acc"] >= res["dev_acc_A5"] - 0.1]
    res["deployed_delta"] = (min(ok, key=lambda c: c["delta"])["delta"] if ok else None)
    OUT["benchmarks"][bench] = res; print(bench, "A5", res["A5_member"], round(res["test_acc_A5"], 2), "MLLM", res["MLLM_member"], round(res["test_acc_MLLM"], 2), "deployed delta", res["deployed_delta"])
    for c in res["curve"]:
        if c["split"] == "test": print(f"   delta {c['delta']:.2f} acc {c['acc']:.2f} detector imgs {c['detector_images_pct']:.0f}% questions {c['detector_questions_pct']:.0f}%")
json.dump(OUT, open(f"{V5}/results/v5_selective_{SET}.json", "w"), indent=1); print("wrote", SET)
