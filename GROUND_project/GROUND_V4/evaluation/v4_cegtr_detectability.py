"""V4 (CPU, existing outputs): which B2-32B-CoT Bool-V3 translation errors are detectable by the CEGTR necessary conditions (D1-D3) derived
from the B1 natural-language text, and are there false alarms on correct formulas? Writes GROUND_V4/results/v4_cegtr_detectability.json."""
import json, os, sys
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; OV = W + "/ontocontrol/v3"
os.environ.update({"VNEXT_W": W, "OC_ODIR": OV, "OC_BOOL_SFX": "boolv3", "OC_BOOL_MODE": "none", "GROUND_DATA": "/ceph_data/tahirahmad/GROUND_v2/data",
                   "GROUND_ROOT": W + "/code/GROUND_project"})
src = open(W + "/code/GROUND_project/scripts/vnext/oc_bool_gpu.py").read(); NB = {"__file__": "x"}; exec(src[:src.index('if MODE == "baselines"')], NB)
from cegtr.cegtr import check, advisory
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula
from ground_onto.exact_sat import equivalent
V2src = open("/home/tahirahmad/GROUND_project/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}
exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H)
U = json.load(open(f"{OV}/user_ontology_boolv3.json")); tb = {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U.items()}
C = Compiler(tb, NB["COCO"]); Cj = json.load(open(f"{OV}/llm_compiled_boolv3_32b_cot.json"))
test = sorted({json.loads(l)["category"] for l in open(f"{OV}/test_user_boolv3.jsonl")})
rows = []
for S in test:
    text = " ".join(NB["scene_rules"](S)); ref = concept_formula(C, S); raw = Cj.get(f"user:{S}", {}).get("raw")
    g = H["parse_robust"](raw) if raw else None
    if g is None: rows.append({"concept": S, "parsed": False}); continue
    correct = equivalent(g, ref); ok, bad = check(g, text, NB["COCO"]); okr, badr = check(ref, text, NB["COCO"]); adv = advisory(g, text, NB["COCO"]); advr = advisory(ref, text, NB["COCO"])
    rows.append({"concept": S, "parsed": True, "correct": correct, "violations": [(k, x) for k, x, _ in bad], "ref_violations": [(k, x) for k, x, _ in badr], "advisory": [x for _, x, _ in adv], "ref_advisory": [x for _, x, _ in advr]})
wrong = [r for r in rows if r["parsed"] and not r["correct"]]; right = [r for r in rows if r["parsed"] and r["correct"]]
OUT = {"n_concepts": len(test), "parsed": sum(r["parsed"] for r in rows), "wrong": len(wrong), "wrong_detected": sum(bool(r["violations"]) for r in wrong),
       "correct": len(right), "false_alarms_on_correct": sum(bool(r["violations"]) for r in right),
       "reference_violations": sum(bool(r["ref_violations"]) for r in rows if r["parsed"]),
       "wrong_flagged_any": sum(bool(r["violations"] or r["advisory"]) for r in wrong), "correct_flagged_advisory": sum(bool(r["advisory"]) for r in right),
       "reference_advisory": sum(bool(r["ref_advisory"]) for r in rows if r["parsed"]), "rows": rows}
print({k: v for k, v in OUT.items() if k != "rows"})
json.dump(OUT, open("/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_cegtr_detectability.json", "w"), indent=1)
