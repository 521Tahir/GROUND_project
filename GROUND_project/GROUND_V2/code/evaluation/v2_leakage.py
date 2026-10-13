"""V2 data-leakage checks for the confirmatory data (id-level; programmatic). Writes GROUND_V2/analysis/leakage_v2.json."""
import json, glob, collections
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; OV = O + "/v2"
J = json.load(open(f"{OV}/images.json")); dev, test = set(J["dev"]), set(J["test"]); fresh = dev | test
def ids(pattern, skip=()):
    s = set()
    for f in glob.glob(pattern, recursive=True):
        if any(x in f for x in skip): continue
        for l in open(f):
            try: s.add(int(json.loads(l)["image_id"]))
            except Exception: pass
    return s
hist = ids(f"{O}/*.jsonl"); lvis = ids(f"{W}/ontocontrol_lvis/**/*.jsonl")
excl = set(int(x) for x in open(f"{OV}/excluded_val2014_ids.txt").read().split())
LF = {json.loads(l)["image_id"]: json.loads(l)["split"] for l in open(f"{O}/leafscores_fast_gx23_s0.jsonl")}
hdev = {i for i, s in LF.items() if s == "dev"}
lv = set(json.load(open(f"{OV}/lvis_overlap_ids.json"))["lvis_overlap_ids"])
def qset(fn): return [json.loads(l) for l in open(f"{OV}/{fn}")]
bd, bt = qset("dev_user_boolv2.jsonl"), qset("test_user_boolv2.jsonl"); U = json.load(open(f"{OV}/user_ontology_boolv2.json"))
fam = lambda qs: sorted({q["family"] for q in qs}); cats = lambda qs: {q["category"] for q in qs}
o1 = set(json.load(open(f"{O}/user_ontology.json")))
def operands(f, acc):
    if isinstance(f, dict):
        for k, v in f.items():
            if k in ("has", "scene") and isinstance(v, str): acc.add(v)
            else: operands(v, acc)
    elif isinstance(f, list): [operands(x, acc) for x in f]
    return acc
used_ops = set().union(*[operands(U[c].get("formula"), set()) for c in U])
R = {"fresh_images": len(fresh), "dev_test_overlap": len(dev & test), "fresh_vs_CHAIR_POPE_exclusion_list": len(fresh & excl),
     "fresh_vs_historical_ontocontrol": len(fresh & hist), "fresh_vs_lvis_split": len(fresh & lvis), "lvis_overlap_dropped_in_analysis": sorted(lv),
     "lvis_overlap_fully_handled": (fresh & lvis) == lv, "fresh_vs_calibrator_dev_images": len(fresh & hdev),
     "boolv2_dev_families": fam(bd), "boolv2_test_families": fam(bt), "boolv2_template_overlap": sorted(set(fam(bd)) & set(fam(bt))),
     "boolv2_dev_test_concept_overlap": len(cats(bd) & cats(bt)), "boolv2_operands_from_o1": sorted(used_ops & o1),
     "retail_mapping_uses_model": False}
json.dump(R, open("/home/tahirahmad/GROUND_project/GROUND_V2/analysis/leakage_v2.json", "w"), indent=1)
print(json.dumps(R, indent=1))
