"""Gold-consistency check (added 2026-10-13 after the Bool-V2 definition/gold mismatch): every Retail and Bool-V2 question's gold must equal the
two-valued value of the SHIPPED ontology file, compiled by ground_onto, under the exhaustive COCO val2014 labels. Writes analysis/gold_check_v2.json."""
import json, sys, zipfile, collections
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide
from ground_onto.semantics import T, F
OV = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v2"
GOLD = collections.defaultdict(set)
with zipfile.ZipFile("/ceph_data/tahirahmad/GROUND_v2/data/coco/annotations_trainval2014.zip") as z:
    for sp in ("train2014", "val2014"):
        inst = json.loads(z.read(f"annotations/instances_{sp}.json")); cn = {c["id"]: c["name"] for c in inst["categories"]}
        for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
LEAVES = sorted(cn.values()); O = OV.rsplit("/", 1)[0]
R = {}
BENCH = [("Retail", OV, "_retail_2021"), ("Bool-V2", OV, "_boolv2")] + [(n, O, s_) for n, s_ in (("o1", ""), ("o2", "_o2"), ("WordNet", "_wn"), ("OpenImages", "_oi"),
         ("o1-misleading", "_lex"), ("o2-misleading", "_o2_lex"), ("o1-neutral", "_neu"), ("o1-Bool", "_bool"))]
for name, base, sfx in BENCH:
    U = json.load(open(f"{base}/user_ontology{sfx}.json")); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U.items()}, LEAVES)
    bad = []; n = 0
    for sp in ("dev", "test"):
        for q in map(json.loads, open(f"{base}/{sp}_user{sfx}.jsonl")):
            dec = {c: (T if c in GOLD[q["image_id"]] else F) for c in LEAVES}; a = decide(C, q["category"], dec)[0]; n += 1
            if (a == "YES") != q["gold"] or a not in ("YES", "NO"): bad.append([q["image_id"], q["category"], q["gold"], a])
    R[name] = {"questions": n, "mismatches": len(bad), "examples": bad[:10], "statuses": dict(collections.Counter(r.status for r in C.R.values()))}
    print(name, R[name]["questions"], "mismatches", len(bad), R[name]["statuses"])
json.dump(R, open(V2 + "/analysis/gold_check_v2.json", "w"), indent=1)
