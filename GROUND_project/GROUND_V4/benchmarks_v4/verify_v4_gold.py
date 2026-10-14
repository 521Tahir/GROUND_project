"""Independent re-computation of every V4 gold label with the GROUND reasoning code (V3 compiler + exact evaluator for propositional
benchmarks; the V4 SMT fragment for counting/attributes), from oracle evidence only. The builder computed gold with its own evaluator;
any mismatch is a bug in one of the two and blocks pre-registration. Writes ontocontrol/v4/GOLD_VERIFICATION.json."""
import json, sys, collections
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula, _miss_leaf
from ground_onto.semantics import T, F, U
from fragment_v4.smt import thorough_value
OV = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4"
V = json.load(open(f"{OV}/vocab.json")); LB = json.load(open(f"{OV}/labels.json"))
def tb(onto): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in onto.items()}
OUT = {}
def check_prop(bench, vocab, state_fn, three=True):
    onto = json.load(open(f"{OV}/ontology_{bench}.json"))["ontology"]; C = Compiler(tb(onto), vocab); res = collections.Counter()
    for sp in ("dev", "test"):
        for l in open(f"{OV}/{sp}_{bench}.jsonl"):
            q = json.loads(l); f = concept_formula(C, q["category"])
            if f is None: res["rejected"] += 1; continue
            st = state_fn(q["image_id"]); dec = {c: st(c) for c in vocab}
            v = eval3(f, dec, "exact"); ans = {T: "YES", F: "NO", U: "UNKNOWN"}[v]
            gold = q["gold3"] if three else ("YES" if q["gold"] else "NO")
            res["ok" if ans == gold else "mismatch"] += 1
    OUT[bench] = dict(res)
coco = lambda i: (lambda c: T if c in set(LB["coco_labels"][str(i)]) else F)
def lvis(i):
    pos, neg = set(LB["lvis_pos"][str(i)]), set(LB["lvis_neg"][str(i)])
    return lambda c: T if c in pos else (F if c in neg else U)
check_prop("partialmix_h", V["COCO"], coco)
check_prop("partialmix_lvis", V["LVIS"], lvis)
check_prop("bool_v4", V["COCO"], coco, three=False)
# world gold (PartialMix-H and PartialMix-W): external names of open GPT concepts take their LVIS world state
EXT = json.load(open(f"{OV}/ext_lvis_partialmix_h.json")); CLOSED = json.load(open(f"{OV}/ext_lvis_closed.json"))
def check_world(bench, strict=False):
    o = json.load(open(f"{OV}/ontology_partialmix_h.json"))["ontology"]; C = Compiler(tb(o), V["COCO"]); res = collections.Counter()
    for sp in ("dev", "test"):
        for l in open(f"{OV}/{sp}_{bench}.jsonl"):
            q = json.loads(l); f = concept_formula(C, q["category"]); i = str(q["image_id"]); pos, neg = set(LB["lvis_pos"][i]), set(LB["lvis_neg"][i])
            dec = {c: (T if c in set(LB["coco_labels"][i]) else F) for c in V["COCO"]}
            for k, ext in EXT.items():
                dec["?" + f"other kinds of {k} not listed"] = T if (ext and set(ext) & pos) else (F if (ext and (CLOSED.get(k) or not strict) and set(ext) <= neg) else U)
            v = eval3(_miss_leaf(f), dec, "exact"); key = "gold3_world_strict" if strict else "gold3_world"
            res["ok" if {T: "YES", F: "NO", U: "UNKNOWN"}[v] == q[key] else "mismatch"] += 1
    OUT[bench + ("_world_strict" if strict else "_world")] = dict(res)
for _b in ("partialmix_h", "partialmix_w"): check_world(_b); check_world(_b, strict=True)
def check_smt(bench):
    onto = json.load(open(f"{OV}/ontology_{bench}.json"))["ontology"]; T_ = tb(onto); res = collections.Counter()
    for sp in ("dev", "test"):
        for l in open(f"{OV}/{sp}_{bench}.jsonl"):
            q = json.loads(l); i = str(q["image_id"]); cnt = LB["counts"][i]; crowd = set(LB["crowd"][i])
            ev = {c: (cnt.get(c, 0), None if c in crowd else cnt.get(c, 0)) for c in V["COCO"]}
            aev = {}
            if bench == "attr_v4":
                by = collections.defaultdict(list)
                for c, cs in LB["vg_colours"][i]: by[c].append(set(cs))
                for c in V["COCO"]:
                    n_c = cnt.get(c, 0); objs = by.get(c, []) if (n_c > 0 or c in crowd) else []   # COCO authoritative for presence
                    for col in V["COLORS"]:
                        k = sum(col in cs for cs in objs); k = k if c in crowd else min(k, n_c)
                        # lower bound = annotated instances with the colour; upper bound = 0 if every instance is covered by a coloured VG object lacking it
                        full = (c not in crowd) and len(objs) >= n_c and all(objs)
                        aev[(c, col)] = (k, k if full else None)
            v = thorough_value(T_, V["COCO"], onto[q["category"]]["formula"], ev, aev, closed=frozenset())
            res["ok" if v == q["gold3"] else "mismatch"] += 1
            if v != q["gold3"] and res["mismatch"] <= 3: res[f"example_{res['mismatch']}"] = 0; OUT.setdefault(bench + "_examples", []).append({"q": q, "smt": v})
    OUT[bench] = dict(res)
check_smt("count_v4"); check_smt("attr_v4")
print(json.dumps(OUT, indent=1, default=str)[:3000]); json.dump(OUT, open(f"{OV}/GOLD_VERIFICATION.json", "w"), indent=1, default=str)
