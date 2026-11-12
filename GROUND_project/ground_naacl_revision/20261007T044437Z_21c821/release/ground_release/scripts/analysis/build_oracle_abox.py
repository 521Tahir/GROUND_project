"""E37 — oracle ABox from COCO val2014 instance annotations: {image key: [[concept id, x0,y0,x1,y1 (normalised)], ...]}
for every val2014 image, keyed by both the COCO file stem (POPE image_source) and the numeric id (CHAIR).
Concept ids come from grounding_v23/categories.json (COCO category → T-Box concept)."""
import json, os, zipfile
from pathlib import Path
D = Path(os.environ["GROUND_DATA"]); C = Path(os.environ["GROUND_CKPT"])
cats = json.load(open(D / "grounding_v23" / "categories.json")); cat2cid = {int(k): v["cid"] for k, v in cats.items()}
zf = zipfile.ZipFile(D / "coco" / "annotations_trainval2014.zip")
inst = json.loads(zf.read("annotations/instances_val2014.json"))
size = {im["id"]: (im["width"], im["height"], im["file_name"][:-4]) for im in inst["images"]}
out = {}; missing = {}
for a in inst["annotations"]:
    if a["category_id"] not in cat2cid:
        missing[a["category_id"]] = missing.get(a["category_id"], 0) + 1; continue
    w, h, stem = size[a["image_id"]]; x, y, bw, bh = a["bbox"]
    box = [cat2cid[a["category_id"]], round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)]
    out.setdefault(str(a["image_id"]), []).append(box)
for iid, (w, h, stem) in size.items():
    out[stem] = out.get(str(iid), [])
p = C / "oracle_abox_coco_val2014.json"; json.dump(out, open(p, "w")); names = {c["id"]: c["name"] for c in inst["categories"]}
print(p, len(size), "images", sum(len(v) for k, v in out.items() if k.isdigit()), "instances; categories without a T-Box concept:", {names[k]: v for k, v in missing.items()})
json.dump({"categories_without_concept": {names[k]: v for k, v in missing.items()}}, open(C / "oracle_abox_coco_val2014.meta.json", "w"))
