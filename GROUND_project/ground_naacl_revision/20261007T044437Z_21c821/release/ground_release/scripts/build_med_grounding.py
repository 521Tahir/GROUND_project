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
# -- SLAKE train + validation: human-answered existence questions ------------------
# 2026-09-25 v2: the first version used detection labels as positives and labels from
# other images of the same body site as negatives. SLAKE detections are not exhaustive
# (an abdominal CT labelled "small bowel" usually also shows the liver), so those
# negatives were often present and the lens DEV AUC read 0.50–0.63. Rows now come from
# SLAKE's own yes/no existence questions: true labels, the test's question type.
pats = [r"^does the (?:picture|image) contain (?:a |an |any )?(.+?)\??$",
        r"^(?:is|are) there (?:a |an |any )?(.+?)(?: in (?:the|this) (?:picture|image).*)?\??$",
        r"^is (?:a |an |the )?(.+?) (?:present|visible|included|shown) in (?:the|this) (?:picture|image)\??$"]
n_slake = 0
for split in ("train", "validation"):
    for r in json.load(open(M / "slake" / f"{split}.json")):
        if r.get("q_lang") != "en" or norm(r["answer"]) not in ("yes", "no"):
            continue
        q = norm(r["question"]); hit = None
        for p_ in pats:
            m = re.match(p_, q)
            if m:
                hit = m.group(1).strip(); break
        if not hit or hit not in c2i:
            continue
        rows.append({"image_id": f"slake/{r['img_name'].split('/')[0]}",
                     "path": str(M / "slake" / "imgs" / r["img_name"]), "cid": c2i[hit],
                     "concept": hit, "gold": int(norm(r["answer"]) == "yes"), "src": "slake_q"})
        n_slake += 1
labels = {}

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
s = {"n": len(rows), "pos": sum(r["gold"] for r in rows), "slake_question_rows": n_slake,
     "vqa_rad_rows": n_rad, "concepts": len({r["cid"] for r in rows})}
json.dump(s, open(out / "build_summary.json", "w"), indent=1)
print(json.dumps(s, indent=1))
