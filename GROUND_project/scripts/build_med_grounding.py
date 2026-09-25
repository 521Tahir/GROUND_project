"""E19-crossdomain (Table XVII): medical grounding DEV split (analogue of grounding_v23).

Writes $GROUND_DATA/grounding_med/dev_presence.jsonl rows
    {image_id, path, cid, concept, gold, src}
used ONLY for the zero-shot lens calibration (scripts/diag/lens_calibrate.py) and the
3-parameter claim-fusion fit (scripts/diag/claim_fusion.py). Never read by any test eval.

Sources (no test split is touched):
  * SLAKE train + validation images (image-disjoint from SLAKE test): positives = the
    image's detection labels; negatives = labels detected on OTHER images of the same
    body location (hard, co-occurring vocabulary) — balanced 1:1 per image.
  * VQA-RAD train existence questions ("is there / are there <X>") whose phrase is a
    T-Box concept, restricted to images that do NOT occur in the VQA-RAD test split;
    gold = the yes/no answer.
"""
import collections, hashlib, io, json, os, random, re, sys
from pathlib import Path
sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
from ground.ontology.store import TBox

D = Path(os.environ["GROUND_DATA"])
M = D / "medvqa"
out = D / "grounding_med"; out.mkdir(parents=True, exist_ok=True)
tb = TBox.load(D / "ontology_med" / "tbox_train.json")
c2i = tb.c2i
rng = random.Random(0)


def norm(s):
    s = s.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 >]", " ", s)).strip()


rows = []
# -- SLAKE train + validation ----------------------------------------------------
meta = {}
for split in ("train", "validation"):
    for r in json.load(open(M / "slake" / f"{split}.json")):
        meta.setdefault(r["img_name"].split("/")[0], (r["img_name"], r.get("location", "")))
labels = {}
for im, (name, loc) in meta.items():
    p = M / "slake" / "imgs" / im / "detection.json"
    if p.exists():
        labs = {norm(k) for o in json.load(open(p)) for k in o}
        labs = {l for l in labs if l in c2i}
        if labs:
            labels[im] = (name, loc, labs)
by_loc = collections.defaultdict(set)
for im, (_, loc, labs) in labels.items():
    by_loc[loc] |= labs
for im, (name, loc, labs) in sorted(labels.items()):
    path = str(M / "slake" / "imgs" / name)
    pos = sorted(labs)
    pool = sorted(by_loc[loc] - labs) or sorted(set(c for v in by_loc.values() for c in v) - labs)
    neg = rng.sample(pool, min(len(pos), len(pool)))
    for c, g in [(c, 1) for c in pos] + [(c, 0) for c in neg]:
        rows.append({"image_id": f"slake/{im}", "path": path, "cid": c2i[c],
                     "concept": c, "gold": g, "src": "slake"})

# -- VQA-RAD train, images absent from test ----------------------------------------
import pandas as pd
R = M / "vqa_rad" / "data"
tr = pd.read_parquet(next(R.glob("train-*.parquet")))
te = pd.read_parquet(next(R.glob("test-*.parquet")))
h = lambda b: hashlib.md5(b["bytes"]).hexdigest()
test_h = set(te.image.map(h))
imgdir = M / "vqa_rad" / "imgs"; imgdir.mkdir(exist_ok=True)
pat = re.compile(r"^(?:is|are) there (?:any |an |a |evidence of (?:an |a )?|signs? of )?(.+?)(?: present| visible| seen| in .*| on .*| of the .*| within .*)?\??$")
n_rad = 0
for _, r in tr.iterrows():
    hh = h(r.image)
    if hh in test_h or norm(r.answer) not in ("yes", "no"):
        continue
    m = pat.match(norm(r.question))
    if not m or m.group(1).strip() not in c2i:
        continue
    p = imgdir / f"{hh}.png"
    if not p.exists():
        from PIL import Image
        Image.open(io.BytesIO(r.image["bytes"])).convert("RGB").save(p)
    c = m.group(1).strip()
    rows.append({"image_id": f"vqarad/{hh}", "path": str(p), "cid": c2i[c], "concept": c,
                 "gold": int(norm(r.answer) == "yes"), "src": "vqa_rad"})
    n_rad += 1

rng.shuffle(rows)
with open(out / "dev_presence.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
s = {"n": len(rows), "pos": sum(r["gold"] for r in rows), "slake_images": len(labels),
     "vqa_rad_rows": n_rad, "concepts": len({r["cid"] for r in rows})}
json.dump(s, open(out / "build_summary.json", "w"), indent=1)
print(json.dumps(s, indent=1))
