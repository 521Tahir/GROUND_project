"""V3 POST-HOC round 3, GPU baselines (after the second internal review; exploratory). Only analyses runs whose queue job completed.
  1. Reasoning-only with chain-of-thought (oc_v3_reason_cot.py): Qwen2.5-32B, compiled definition + GROUND-ONTO V3's leaf decisions as text, no image;
     parsed final answer; an unparsable output counts as wrong. Fixed 400-question TEST subsets.
  2. Misleading names (v3_build_misleading.py): Bool-V3 with every scene concept renamed to a real scene name; B0/B1/B1-c (7B) re-run; thresholds on
     the renamed DEV. GROUND-ONTO V3 is re-run on the renamed ontology and its answers are compared with the original ones (renaming invariance).
Writes GROUND_V3/results/TABLE_DATA/v3_posthoc5.json."""
import json, os
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; src = open(V3 + "/code/evaluation/v3_heldout.py").read()
G = {"__name__": "v3_posthoc5"}; exec(src[:src.index("# ======================= HV3-1")].replace('json.dump(OUT', '(lambda *a, **k: None)(OUT'), G)
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula
qt, bt, bd, OV = G["qt"], G["bt"], G["bd"], G["OV"]; metrics, pboot, fit_tau, gb = G["metrics"], G["pboot"], G["fit_tau"], G["gb"]
pm_v3, pv3 = G["pm_v3"], G["pv3"]; K = lambda q: (q["image_id"], q["category"]); DONE_Q = "/ceph_data/tahirahmad/GROUND_v2/queue_vn89/done"
OUT = {"status": "post-hoc round 3 GPU baselines (after the second internal review); exploratory"}
if os.path.exists(f"{DONE_Q}/V3Rcot_b83203f4b5_s0.json"):
    R = {}
    for l in open(f"{OV}/reason_32b_cot.jsonl"): r = json.loads(l); R[(r["bench"], r["image_id"], r["category"])] = r
    ti = [i for i, q in enumerate(qt) if ("partialmix",) + K(q) in R]; tq = [qt[i] for i in ti]
    pred = [{"yes": "YES", "no": "NO", "unknown": "UNKNOWN"}.get(R[("partialmix",) + K(q)]["answer"], "NONE") for q in tq]
    ref = np.array([pm_v3[i] == qt[i]["gold3"] for i in ti], float); c = np.array([a == q["gold3"] for a, q in zip(pred, tq)], float)
    OUT["PartialMix_reasoning_cot_32b"] = {**metrics(pred, tq), "n_test": len(tq), "unparsed": pred.count("NONE"), "v3_same_questions": 100 * float(ref.mean()),
                                           "at_budget": sum(R[("partialmix",) + K(q)]["gen_tokens"] >= R[("partialmix",) + K(q)].get("max_tokens", 640) for q in tq),
                                           "vs_v3": pboot(ref - c, [q["image_id"] for q in tq], [q["category"] for q in tq])}
    bi = [i for i, q in enumerate(bt) if ("boolv3",) + K(q) in R]
    pb = np.array([R[("boolv3",) + K(bt[i])]["answer"] == "yes" if R[("boolv3",) + K(bt[i])]["answer"] in ("yes", "no") else (not bt[i]["gold"]) for i in bi])
    g_ = gb[bi]; OUT["BoolV3_reasoning_cot_32b"] = {"n_test": len(bi), "acc": 100 * float(np.mean(pb == g_)), "unparsed": sum(R[("boolv3",) + K(bt[i])]["answer"] not in ("yes", "no") for i in bi),
                                                     "at_budget": sum(R[("boolv3",) + K(bt[i])]["gen_tokens"] >= R[("boolv3",) + K(bt[i])].get("max_tokens", 640) for i in bi), "v3_same_questions": 100 * float(np.mean(pv3[bi] == g_)),
                                                     "vs_v3": pboot((pv3[bi] == g_).astype(float) - (pb == g_).astype(float), [bt[i]["image_id"] for i in bi], [bt[i]["category"] for i in bi])}
if os.path.exists(f"{DONE_Q}/V3Bmisl_b83203f4b5_s0.json"):
    MAP = json.load(open(f"{OV}/boolv3misl_name_map.json")); INV = {v: k for k, v in MAP.items()}
    BL = {sp: {(r["image_id"], INV[r["category"]]): r for r in map(json.loads, open(f"{OV}/baselines_{sp}_user_boolv3misl.jsonl"))} for sp in ("dev", "test")}
    BLo = {sp: {(r["image_id"], r["category"]): r for r in map(json.loads, open(f"{OV}/baselines_{sp}_user_boolv3.jsonl"))} for sp in ("dev", "test")}
    res = {}
    for m, fld in (("B0", "m_B0"), ("B1", "m_B1_rules"), ("B1-c", "m_B1_compiled")):
        for tag, B in (("misleading", BL), ("original", BLo)):
            t_ = fit_tau([B["dev"][K(q)][fld] for q in bd], [q["gold"] for q in bd]); pr = np.array([B["test"][K(q)][fld] > t_ for q in bt])
            res[f"{m} {tag}"] = {"acc": 100 * float(np.mean(pr == gb)), "vs_v3": pboot((pv3 == gb).astype(float) - (pr == gb).astype(float), [q["image_id"] for q in bt], [q["category"] for q in bt])}
    U2 = json.load(open(f"{OV}/user_ontology_boolv3misl.json")); tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
    C2 = Compiler(tb(U2), G["LEAVES"]); same = all(json.dumps(concept_formula(C2, MAP[c]), sort_keys=True) == json.dumps(G["REF"][c], sort_keys=True) for c in {q["category"] for q in bt})
    OUT["BoolV3_misleading"] = {**res, "v3_formulas_identical_after_renaming": same, "n_test": len(bt)}
    OUT["BoolV3_misleading_B1c"] = {"n_test": len(bt), "acc": res["B1-c misleading"]["acc"], "vs_v3": res["B1-c misleading"]["vs_v3"], "v3_same_questions": 100 * float(np.mean(pv3 == gb))}
print(json.dumps(OUT, indent=1, default=float)[:3000])
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_posthoc5.json", "w"), indent=1, default=float)
