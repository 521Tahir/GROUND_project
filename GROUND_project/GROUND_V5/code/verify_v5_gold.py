"""Independent gold verification for the V5 benchmarks: every question's gold is recomputed from the exhaustive COCO labels with the V3
compiler and exact evaluator (a different program from the builder's recursive evaluator). Writes GROUND_V5/results/v5_gold_verification.json."""
import json, sys, zipfile, collections
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula, eval3, is_unate
from ground_onto.semantics import T, F, U
O = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v5"; D = "/ceph_data/tahirahmad/GROUND_v2/data"
inst = json.loads(zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip").read("annotations/instances_val2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; COCO = sorted(cn.values()); GOLD = collections.defaultdict(set)
for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}; OUT = {}
PM = json.load(open(f"{O}/user_ontology_partialmix.json")); CPM = Compiler(tb(PM), COCO); r = collections.Counter()
for sp in ("dev", "test"):
    for l in open(f"{O}/{sp}_user_partialmix.jsonl"):
        q = json.loads(l); dec = {c: (T if c in GOLD[q["image_id"]] else F) for c in COCO}
        r[f"{sp}_n"] += 1; r[f"{sp}_mismatch"] += decide(CPM, q["category"], dec)[0] != q["gold3"]; r[f"{sp}_gold_{q['gold3']}"] += 1
OUT["PartialMix-V5"] = dict(r, statuses=dict(collections.Counter(CPM.R[k].status for k in PM)))
BV = json.load(open(f"{O}/user_ontology_boolv3.json")); CB = Compiler(tb(BV), COCO); r = collections.Counter()
for sp in ("dev", "test"):
    for l in open(f"{O}/{sp}_user_boolv3.jsonl"):
        q = json.loads(l); dec = {c: (T if c in GOLD[q["image_id"]] else F) for c in COCO}; f = concept_formula(CB, q["category"])
        r[f"{sp}_n"] += 1; r[f"{sp}_mismatch"] += (A3[eval3(f, dec, "exact")] == "YES") != q["gold"]; r[f"{sp}_nonunate"] += not is_unate(f); r[f"{sp}_gold_{q['gold']}"] += 1
OUT["Bool-V5"] = dict(r, templates=dict(collections.Counter(v["template"] for v in BV.values() if v.get("scene"))))
json.dump(OUT, open("/home/tahirahmad/GROUND_project/GROUND_V5/results/v5_gold_verification.json", "w"), indent=1); print(json.dumps(OUT, indent=1))
