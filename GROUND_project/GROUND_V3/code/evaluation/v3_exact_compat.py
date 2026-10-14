"""V3 Phase 1.4: historical compatibility of the exact SAT evaluator.
For every TEST (and DEV) question of o1-Bool (historical, A4 evidence, V2 band from m3_semantics.json) and Bool-V2 (fresh, A4-plain, V2 band
from heldout.json), and for the flat Retail-CLOSED questions, compute the answer under
  v3   : exact supervaluation (Kleene -> unate shortcut -> SAT, no cap)          [GROUND-ONTO V3]
  v2   : V2 implementation (enumeration up to 16 undetermined leaves, then Kleene)
  enum : independent brute force where <= 22 undetermined variables, else Z3 oracle
and report every question where v3 != v2 (with the cause), every disagreement v3 vs reference (must be 0), the number of questions in which
the V2 cap was reached, and evaluator timing. Writes GROUND_V3/results/TABLE_DATA/v3_exact_compat.json."""
import json, sys, time, itertools
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula, eval_formula, eval3, is_unate, literals, _miss_leaf
from ground_onto.semantics import T, F, U
from ground_onto import verify_z3 as Z
_hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(_hs[:_hs.index("# ---------------- generic evaluation of one benchmark")], H)
G = {}; exec(open("/home/tahirahmad/GROUND_project/GROUND_V1/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0], G)
def ref_value(g, dec):
    und = sorted({c for c, _ in literals(g) if dec.get(c, U) == U})
    if len(und) <= 22:
        seen = set()
        for bits in itertools.product((T, F), repeat=len(und)):
            a = dict(dec); a.update(zip(und, bits)); seen.add(eval_formula(g, a))
            if len(seen) == 2: return U
        return seen.pop()
    kb = {n: (v == T) for n, v in dec.items() if v in (T, F)}
    return T if Z.entailed(g, kb) else F if Z.refuted(g, kb) else U
def run(name, onto, qfiles, prob, lo, hi, ok):
    U_ = json.load(open(onto)); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U_.items()}, H["LEAVES"])
    R = {"n": 0, "non_unate": 0, "v2_cap_reached": 0, "v3_ne_v2": [], "v3_ne_ref": 0, "kleene_ne_v3": 0, "t_v3_ms": 0.0, "max_undetermined": 0}
    for qf in qfiles:
        for q in map(json.loads, open(qf)):
            if not ok(q): continue
            f = concept_formula(C, q["category"]); g = _miss_leaf(f)
            dec = {c: (T if prob(q["image_id"], c) > hi else F if prob(q["image_id"], c) <= lo else U) for c in H["LEAVES"]}
            t0 = time.perf_counter(); v3 = eval3(f, dec, "exact"); R["t_v3_ms"] += 1000 * (time.perf_counter() - t0)
            v2 = eval3(f, dec, "v2"); kl = eval_formula(g, dec); rf = ref_value(g, dec)
            und = len({c for c, _ in literals(g) if dec.get(c, U) == U}); R["max_undetermined"] = max(R["max_undetermined"], und)
            R["n"] += 1; nu = not is_unate(g); R["non_unate"] += nu
            R["v2_cap_reached"] += (nu and kl == U and und > 16)
            if v3 != v2: R["v3_ne_v2"].append({"split": "test" if "test_" in qf else "dev", "image_id": q["image_id"], "category": q["category"], "v3": v3, "v2": v2,
                                               "cause": "V2 enumeration cap (>16 undetermined, Kleene fallback)" if und > 16 else "other"})
            R["v3_ne_ref"] += (v3 != rf); R["kleene_ne_v3"] += (kl != v3)
    R["t_v3_ms_mean"] = R["t_v3_ms"] / max(1, R["n"]); R["n_v3_ne_v2"] = len(R["v3_ne_v2"])
    print(name, {k: v for k, v in R.items() if k != "v3_ne_v2"}, flush=True); return R
OUT = {}
m3 = json.load(open(V2 + "/results/TABLE_DATA/m3_semantics.json"))["o1-Bool"]["v2_banded"]
okh = lambda q: q["image_id"] in G["LF"] and q["image_id"] in G["OW"]
OUT["o1-Bool"] = run("o1-Bool", f"{H['O']}/user_ontology_bool.json", [f"{H['O']}/dev_user_bool.jsonl", f"{H['O']}/test_user_bool.jsonl"],
                     lambda i, c: G["prob"](G["CAL2"], G["feat2"], i, c), m3["lo"], m3["hi"], okh)
h = json.load(open(V2 + "/results/TABLE_DATA/heldout.json")); okf = lambda q: q["image_id"] in H["READY"]
for bm, onto, sfx in (("Bool-V2", "user_ontology_boolv2.json", "_boolv2"), ("Retail-CLOSED", "user_ontology_retail_2021.json", "_retail_2021")):
    r = h[bm]["v2_rule"]
    OUT[bm] = run(bm, f"{H['OV']}/{onto}", [f"{H['OV']}/dev_user{sfx}.jsonl", f"{H['OV']}/test_user{sfx}.jsonl"], H["p"], r["lo"], r["hi"], okf)
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_exact_compat.json", "w"), indent=1)
