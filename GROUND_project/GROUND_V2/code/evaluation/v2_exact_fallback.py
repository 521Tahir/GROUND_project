"""How often does eval3 fall back to plain Kleene (non-unate formula, Kleene U, > MAX_ENUM undetermined leaves)? And how often does the exact
value differ from plain strong Kleene? Counted on every TEST question of o1-Bool (historical, A4, V2 band) and Bool-V2 (fresh, A4-plain, V2 band
from heldout.json). Writes results/TABLE_DATA/exact_fallback.json."""
import json, sys
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula, eval_formula, eval3, is_unate, MAX_ENUM, _miss_leaf
from ground_onto.semantics import T, F, U
_hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(_hs[:_hs.index("# ---------------- generic evaluation of one benchmark")], H)
G = {}; exec(open("/home/tahirahmad/GROUND_project/GROUND_V1/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0], G)
def leaves(f):
    k = next(iter(f))
    if k in ("leaf", "missing"): return [f.get("leaf") or f.get("missing")]
    if k == "not": return leaves(f["not"])
    return [x for y in f[k] for x in leaves(y)]
def count(tbox_path, qs, prob, lo, hi):
    U_ = json.load(open(tbox_path)); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U_.items()}, H["LEAVES"])
    n = fallback = differs = nonunate = 0
    for q in qs:
        f = concept_formula(C, q["category"]); dec = {c: (T if prob(q["image_id"], c) > hi else F if prob(q["image_id"], c) <= lo else U) for c in H["LEAVES"]}
        k = eval_formula(f, dec); x = eval3(f, dec, "exact"); n += 1; nonunate += not is_unate(f)
        und = {c for c in leaves(f) if dec.get(c, U) == U}
        if k == U and not is_unate(f) and len(und) > MAX_ENUM: fallback += 1
        differs += (k != x)
    return {"n": n, "non_unate_questions": nonunate, "fallback_to_kleene": fallback, "exact_differs_from_kleene": differs}
OUT = {}
m3 = json.load(open(V2 + "/results/TABLE_DATA/m3_semantics.json"))["o1-Bool"]["v2_banded"]
qb = [q for q in map(json.loads, open(f"{H['O']}/test_user_bool.jsonl")) if q["image_id"] in G["LF"] and q["image_id"] in G["OW"]]
OUT["o1-Bool"] = count(f"{H['O']}/user_ontology_bool.json", qb, lambda i, c: G["prob"](G["CAL2"], G["feat2"], i, c), m3["lo"], m3["hi"])
h = json.load(open(V2 + "/results/TABLE_DATA/heldout.json")); r = h["Bool-V2"]["v2_rule"]
qv = [q for q in map(json.loads, open(f"{H['OV']}/test_user_boolv2.jsonl")) if q["image_id"] in H["READY"]]
OUT["Bool-V2"] = count(f"{H['OV']}/user_ontology_boolv2.json", qv, H["p"], r["lo"], r["hi"])
json.dump(OUT, open(V2 + "/results/TABLE_DATA/exact_fallback.json", "w"), indent=1); print(OUT)
