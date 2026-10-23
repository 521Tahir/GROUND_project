"""Exploratory (post-hoc): OPERATING-POINT TRANSFER. The deployed member and thresholds selected on one benchmark's DEV are applied unchanged to
another benchmark's TEST (with that benchmark's own calibrated probabilities), and compared with the target's own DEV-selected member.
Three-state: PartialMix (V3 split) <-> PartialMix-V5. Forced: Bool-V3, Bool-V5, Bool-V2, o1-Bool (historical). All TEST splits were inspected
before this analysis except the Stage-B ones, which were scored once by the confirmatory run; nothing is selected here.
Usage: python3 v5_transfer.py  -> GROUND_V5/results/v5_transfer.json"""
import json, os, sys
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import Agg, bounds, three_state, forced, leaves_of
from ground_v5.family import Family
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; O = f"{W}/ontocontrol"; CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json"))
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}; exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H); LEAVES = H["LEAVES"]
tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
R = {k: json.load(open(f"{V5}/results/{f}")) for k, f in (("v5", "v5_confirmatory.json"), ("v3", "v5_confirmatory_v3.json"), ("v2", "v5_posthoc_v2.json"), ("hist", "v5_posthoc_hist.json"))}
# benchmark: (set dir, calib set, question suffix, ontology file, mode, deployed record)
BENCH = {"PartialMix (V3)": ("v3", "v3", "_partialmix", "user_ontology_partialmix.json", "three", R["v3"]["PartialMix-V5"]),
         "PartialMix-V5": ("v5", "v5", "_partialmix", "user_ontology_partialmix.json", "three", R["v5"]["PartialMix-V5"]),
         "Bool-V3": ("v3", "v3", "_boolv3", "user_ontology_boolv3.json", "forced", R["v3"]["Bool-V5"]),
         "Bool-V5": ("v5", "v5", "_boolv3", "user_ontology_boolv3.json", "forced", R["v5"]["Bool-V5"]),
         "Bool-V2": ("v2", "v2", "_boolv2", "user_ontology_boolv2.json", "forced", R["v2"]["benchmarks"]["Bool-V2"]),
         "o1-Bool": ("", "hist", "_bool", "user_ontology_bool.json", "forced", R["hist"]["benchmarks"]["o1-Bool"])}
DATA = {}
for name, (d, cs, sfx, onto, mode, dep) in BENCH.items():
    P = {int(i): v for i, v in json.load(open(f"{O}/v5/calib/{cs}_A5.json")).items()}; OV = f"{O}/{d}" if d else O
    excl = set(json.load(open(f"{OV}/lvis_overlap_ids.json"))["lvis_overlap_ids"]) if d == "v2" and os.path.exists(f"{OV}/lvis_overlap_ids.json") else set()
    qt = [q for q in map(json.loads, open(f"{OV}/test_user{sfx}.jsonl")) if q["image_id"] in P and q["image_id"] not in excl]
    C = Compiler(tb(json.load(open(f"{OV}/{onto}"))), LEAVES); FORMS = {q["category"]: concept_formula(C, q["category"]) for q in qt}
    DATA[name] = (P, qt, FORMS, mode, dep)
def apply(member, op, P, qt, FORMS, mode):
    fam = Family(CFG, lambda i, c: P[i][c], FORMS, LEAVES); force = lambda a_, pol: [(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in a_]
    agg = Agg(op["agg"]["kind"], op["agg"].get("L", 1.0)) if "agg" in op else None
    if member == "crisp": ans = fam.band_answers(qt, op["tau"], op["tau"]); return ans if mode == "three" else force(ans, op["u_policy"])
    if member == "band": ans = fam.band_answers(qt, *op["band"]); return ans if mode == "three" else force(ans, op["u_policy"])
    B = fam.agg_bounds(qt, agg)
    if mode == "three": dec = ["UNKNOWN" if x is None else three_state(x[0], x[1], op["a"], op["b"]) for x in B]
    else: dec = [False if x is None else forced(x[0], x[1], op["t"]) for x in B]
    if member.startswith("hybrid"):
        keep = fam.band_answers(qt, *op["band"])
        dec = [(k if mode == "three" else k == "YES") if k != "UNKNOWN" else x for k, x in zip(keep, dec)]
    return dec
def acc(pred, qt, mode): return 100 * float(np.mean([(a == q["gold3"]) if mode == "three" else (bool(a) == q["gold"]) for a, q in zip(pred, qt)]))
OUT = {"status": "exploratory, post-hoc; operating points transferred unchanged, target calibrator", "matrix": {}}
for src, (Ps, qs, Fs, ms, deps) in DATA.items():
    for tgt, (Pt, qt, Ft, mt, dept) in DATA.items():
        if ms != mt: continue
        a = acc(apply(deps["selected"]["member"], deps["selected"]["op"], Pt, qt, Ft, mt), qt, mt)
        own = dept["methods"]["GROUND-ONTO V5"]; own_acc = own.get("acc3", own.get("acc"))
        OUT["matrix"][f"{src} -> {tgt}"] = {"source_member": deps["selected"]["member"], "source_op": deps["selected"]["op"], "target_own_member": dept["selected"]["member"], "acc_transferred": a, "acc_target_own": own_acc, "loss": own_acc - a}
        print(f"{src:16s} -> {tgt:16s} {deps['selected']['member']:16s} transferred {a:6.2f}  target own {own_acc:6.2f}  loss {own_acc - a:+.2f}")
json.dump(OUT, open(f"{V5}/results/v5_transfer.json", "w"), indent=1); print("wrote v5_transfer.json")
