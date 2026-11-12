"""Hypernym existence DEV set (GROUND-X, ADR-005): "Is there an animal / a
vehicle / any food / any furniture / an appliance / any sports equipment in
the image?" on the held-out COCO-TRAIN grounding DEV images. Gold comes from
an EXTERNAL standard — the COCO supercategory of the annotated instances —
never from our T-Box, so the set measures whether an ontology's hierarchy
(the ABox lift, §1′) helps answer category-level claims. Per image: up to 2
present and 2 absent hypernyms (absent = no annotated instance of any member
category; the same closed-world assumption POPE makes).

usage: python scripts/build_hyper_presence.py   → $GROUND_DATA/grounding/dev_presence_hyper.jsonl
"""
import json, os, random, zipfile
from pathlib import Path

HYPER = {"animal": "an animal", "vehicle": "a vehicle", "food": "any food",
         "furniture": "any furniture", "appliance": "an appliance", "sports": "any sports equipment"}
NAME = {"animal": "animal", "vehicle": "vehicle", "food": "food", "furniture": "furniture",
        "appliance": "appliance", "sports": "sports equipment"}
data = Path(os.environ["GROUND_DATA"])
z = zipfile.ZipFile(data / "coco" / "annotations_trainval2014.zip")
ann = json.load(z.open([x for x in z.namelist() if "instances_train2014" in x][0]))
super_of = {c["id"]: c["supercategory"] for c in ann["categories"]}
imgs = {im["id"]: im for im in ann["images"]}
dev_ids = [json.loads(l)["image_id"] for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "coco_dev_regions.jsonl")]
dev = set(dev_ids)
present = {}
for a in ann["annotations"]:
    if a["image_id"] in dev and not a.get("iscrowd", 0):
        present.setdefault(a["image_id"], set()).add(super_of[a["category_id"]])
rng = random.Random(7); n = 0
with open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "dev_presence_hyper.jsonl", "w") as f:
    for i in sorted(dev):
        pres = [h for h in HYPER if h in present.get(i, set())]
        absn = [h for h in HYPER if h not in present.get(i, set())]
        for h, g in [(h, 1) for h in rng.sample(pres, min(2, len(pres)))] + [(h, 0) for h in rng.sample(absn, min(2, len(absn)))]:
            f.write(json.dumps({"image_id": i, "file": imgs[i]["file_name"], "hyper": h, "concept": NAME[h],
                                "question": f"Is there {HYPER[h]} in the image?", "gold": g}) + "\n"); n += 1
print("queries", n, "images", len(dev))
