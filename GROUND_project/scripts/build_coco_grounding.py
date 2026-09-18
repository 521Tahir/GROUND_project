"""E17 — COCO-train region labels for the GROUND-X region-concept router and
the grounding DEV split (ADR-005 §1).

Outputs ($GROUND_DATA/grounding/):
  coco_train_regions.jsonl   one line per image: file, w, h, [(cid, x0,y0,x1,y1)]
                             with boxes normalised to [0,1] (router training)
  coco_dev_regions.jsonl     same, for the 5,000 held-out DEV images (seed 0)
  dev_presence.jsonl         POPE-style presence queries on DEV images:
                             per image 3 present + 3 absent COCO concepts
                             (absent sampled from the 40 most frequent
                             categories, i.e. "popular"-style hard negatives)
  categories.json            COCO category -> T-Box concept id (with aliases)

Leakage: DEV images come from train2014 only; val2014 (POPE / CHAIR / AMBER
pool) is never read here. Every layer / pooling / threshold selection for the
router, evidence and brake is made on DEV.
"""
import json, os, random, sys, zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.eval.extractor import PhraseMatcher, _norm_words

ALIASES = {"handbag": "bag", "suitcase": "bag", "skis": "ski",
           "donut": "doughnut", "tv": "television", "remote": "remote control",
           "hot dog": "hotdog", "cell phone": "telephone", "hair drier": "dryer",
           "teddy bear": "teddy", "stop sign": "signboard", "wine glass": "wineglass",
           "potted plant": "houseplant", "sports ball": "ball", "fire hydrant": "hydrant"}
SKIP = {"traffic light"}          # no T-Box concept; unlabelled rather than mislabelled
DEV_N, SEED = 5000, 0

data = Path(os.environ["GROUND_DATA"]); out = data / os.environ.get("GROUND_GROUNDING_DIR", "grounding"); out.mkdir(exist_ok=True)
tb = TBox.load(os.environ.get("GROUND_TBOX", os.environ["GROUND_CKPT"] + "/geometry_s0/tbox_train_pruned.json"))
names = tb.concepts; matcher = PhraseMatcher(names)
z = zipfile.ZipFile(data / "coco" / "annotations_trainval2014.zip")
inst = json.loads(z.read("annotations/instances_train2014.json"))

cat2cid = {}
name2id = {n: i for i, n in enumerate(names)}
for c in inst["categories"]:
    if c["name"] in SKIP:
        continue
    q = ALIASES.get(c["name"], c["name"])
    if q in name2id:                       # exact full-phrase concept wins
        cid = name2id[q]
    else:
        hits = [cid for _, _, cid in matcher.find(_norm_words(q))]
        assert hits, f"category {c['name']!r} ({q!r}) not in the T-Box"
        cid = hits[-1]
    cat2cid[c["id"]] = {"name": c["name"], "query": q, "cid": cid,
                        "concept": names[cid]}
json.dump(cat2cid, open(out / "categories.json", "w"), indent=1)

imgs = {im["id"]: im for im in inst["images"]}
per_img = {}
for a in inst["annotations"]:
    if a.get("iscrowd", 0) or a["category_id"] not in cat2cid:
        continue
    im = imgs[a["image_id"]]; x, y, w, h = a["bbox"]
    if w < 4 or h < 4:
        continue
    per_img.setdefault(a["image_id"], []).append(
        (cat2cid[a["category_id"]]["cid"], round(x / im["width"], 4), round(y / im["height"], 4),
         round((x + w) / im["width"], 4), round((y + h) / im["height"], 4)))

ids = sorted(per_img); random.Random(SEED).shuffle(ids)
dev_ids, train_ids = set(ids[:DEV_N]), ids[DEV_N:]
freq = Counter(c for boxes in per_img.values() for c, *_ in boxes)
popular = [c for c, _ in freq.most_common(40)]


def dump(path, id_list):
    with open(path, "w") as f:
        for i in id_list:
            im = imgs[i]
            f.write(json.dumps({"image_id": i, "file": im["file_name"], "w": im["width"],
                                "h": im["height"], "boxes": per_img[i]}) + "\n")


dump(out / "coco_train_regions.jsonl", train_ids)
dump(out / "coco_dev_regions.jsonl", sorted(dev_ids))
rng = random.Random(SEED + 1)
with open(out / "dev_presence.jsonl", "w") as f:
    for i in sorted(dev_ids):
        present = sorted({c for c, *_ in per_img[i]})
        absent_pool = [c for c in popular if c not in present]
        pres = rng.sample(present, min(3, len(present)))
        abs_ = rng.sample(absent_pool, min(3, len(absent_pool)))
        for c, g in [(c, 1) for c in pres] + [(c, 0) for c in abs_]:
            f.write(json.dumps({"image_id": i, "file": imgs[i]["file_name"],
                                "cid": c, "concept": names[c], "gold": g}) + "\n")
print(f"train images {len(train_ids)} dev images {len(dev_ids)} "
      f"boxes {sum(len(v) for v in per_img.values())} categories {len(cat2cid)} "
      f"-> {out}")
