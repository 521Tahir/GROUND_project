"""Ontology correctness on the visual vocabulary against an EXTERNAL gold
standard: COCO supercategories. For each COCO category whose supercategory has
a natural-language hypernym concept in the T-Box (animal, vehicle, food,
furniture, appliance, electronic device, sports equipment, accessory), does
the T-Box closure entail  category ⊑* hypernym?  Reports per-hypernym recall
(gold members entailed) and precision (COCO categories the closure puts under
the hypernym that COCO assigns elsewhere), plus the list of misses.

usage: python scripts/diag/tbox_visual_check.py [--tbox path] [--out dir]
"""
import argparse, json, os, sys, zipfile
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox

SUPER = {"animal": "animal", "vehicle": "vehicle", "food": "food", "furniture": "furniture",
         "appliance": "appliance", "electronic": "electronic device",
         "sports": "sports equipment", "accessory": "accessory"}

ap = argparse.ArgumentParser()
ap.add_argument("--tbox", default=os.environ["GROUND_CKPT"] + "/geometry_v22_s0/tbox_train_pruned.json")
ap.add_argument("--out", default=None); args = ap.parse_args()
tb = TBox.load(args.tbox); idx = {n: i for i, n in enumerate(tb.concepts)}; anc = tb.sub_closure()
cats = json.load(open(os.environ["GROUND_DATA"] + "/grounding/categories.json"))
# resolve COCO categories BY NAME in the T-Box under test (stored cids belong to
# the vocabulary categories.json was built against); COCO name first, then the
# aliased concept name
for v in cats.values():
    v["cid"] = idx.get(v["name"], idx.get(v["concept"], -1))
cats = {k: v for k, v in cats.items() if v["cid"] >= 0}
z = zipfile.ZipFile(os.environ["GROUND_DATA"] + "/coco/annotations_trainval2014.zip")
coco = json.load(z.open([x for x in z.namelist() if "instances_train2014" in x][0]))["categories"]
super_of = {c["name"]: c["supercategory"] for c in coco}
res = {"tbox": args.tbox, "per_hypernym": {}, "misses": [], "spurious": []}
tot_hit = tot_gold = 0
for s, hname in SUPER.items():
    h = idx.get(hname)
    gold = [(k, v) for k, v in cats.items() if super_of.get(v["name"]) == s]
    hit = [v["name"] for k, v in gold if h is not None and h in anc.get(v["cid"], set())]
    miss = [v["name"] for k, v in gold if not (h is not None and h in anc.get(v["cid"], set()))]
    spur = [v["name"] for k, v in cats.items() if h is not None and h in anc.get(v["cid"], set())
            and super_of.get(v["name"]) not in (s, "person", "outdoor", "indoor", "kitchen")]
    res["per_hypernym"][hname] = {"in_tbox": h is not None, "gold": len(gold), "entailed": len(hit),
                                  "recall": len(hit) / max(len(gold), 1), "spurious": spur}
    res["misses"] += [f"{m} ⋢* {hname}" for m in miss]; res["spurious"] += [f"{m} ⊑* {hname} (COCO: {super_of.get(m)})" for m in spur]
    tot_hit += len(hit); tot_gold += len(gold)
res["recall_all"] = tot_hit / max(tot_gold, 1); res["n_spurious"] = len(res["spurious"])
print(json.dumps(res, indent=1, ensure_ascii=False))
if args.out:
    os.makedirs(args.out, exist_ok=True); json.dump(res, open(os.path.join(args.out, "tbox_visual_check.json"), "w"), indent=1, ensure_ascii=False)
