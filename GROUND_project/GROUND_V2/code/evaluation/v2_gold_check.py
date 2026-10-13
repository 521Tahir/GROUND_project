"""Gold-consistency check (added 2026-10-13 after the Bool-V2 definition/gold mismatch): every Retail and Bool-V2 question's gold must equal the
two-valued value of the SHIPPED ontology file, compiled by ground_onto, under the exhaustive COCO val2014 labels. Writes analysis/gold_check_v2.json."""
import json, sys, zipfile, collections
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide
from ground_onto.semantics import T, F
OV = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v2"
with zipfile.ZipFile("/ceph_data/tahirahmad/GROUND_v2/data/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_val2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; LEAVES = sorted(cn.values()); GOLD = collections.defaultdict(set)
for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
R = {}
for name, onto, sfx in (("Retail", "user_ontology_retail_2021.json", "_retail_2021"), ("Bool-V2", "user_ontology_boolv2.json", "_boolv2")):
    U = json.load(open(f"{OV}/{onto}")); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U.items()}, LEAVES)
    bad = []; n = 0
    for sp in ("dev", "test"):
        for q in map(json.loads, open(f"{OV}/{sp}_user{sfx}.jsonl")):
            dec = {c: (T if c in GOLD[q["image_id"]] else F) for c in LEAVES}; a = decide(C, q["category"], dec)[0]; n += 1
            if (a == "YES") != q["gold"] or a not in ("YES", "NO"): bad.append([q["image_id"], q["category"], q["gold"], a])
    R[name] = {"questions": n, "mismatches": len(bad), "examples": bad[:10], "statuses": dict(collections.Counter(r.status for r in C.R.values()))}
    print(name, R[name]["questions"], "mismatches", len(bad), R[name]["statuses"])
json.dump(R, open(V2 + "/analysis/gold_check_v2.json", "w"), indent=1)
