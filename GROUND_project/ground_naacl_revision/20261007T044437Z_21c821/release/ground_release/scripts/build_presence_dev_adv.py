"""POPE-style ADVERSARIAL negatives for the grounding DEV split (GROUND-X, ADR-005).
`dev_presence.jsonl` samples absent objects from the 40 most frequent categories
(POPE-random/popular style). POPE-adversarial instead asks about the absent
objects that most often CO-OCCUR with the objects present, which is where
visual evidence for a plausible-but-absent object is most misleading. This
builder mirrors that recipe on the held-out COCO-TRAIN DEV images (never
COCO-val): per image, up to 3 present objects (gold 1) and the 3 absent
categories with the highest co-occurrence count with the present set (gold 0).
Co-occurrence counts come from the TRAIN images of the grounding split only.

usage: [GROUND_GROUNDING_DIR=grounding_v23] python scripts/build_presence_dev_adv.py
  → $GROUND_DATA/<dir>/dev_presence_adv.jsonl
"""
import json, os, random
from collections import Counter, defaultdict
from pathlib import Path

data = Path(os.environ["GROUND_DATA"]) / os.environ.get("GROUND_GROUNDING_DIR", "grounding")
cats = json.load(open(data / "categories.json"))
name_of = {v["cid"]: v["concept"] for v in cats.values()}
train = [json.loads(l) for l in open(data / "coco_train_regions.jsonl")]
dev = [json.loads(l) for l in open(data / "coco_dev_regions.jsonl")]
cooc = defaultdict(Counter)
for r in train:
    present = {b[0] for b in r["boxes"]}
    for a in present:
        for b in present:
            if a != b:
                cooc[a][b] += 1
rng = random.Random(11); n = 0
with open(data / "dev_presence_adv.jsonl", "w") as f:
    for r in dev:
        present = sorted({b[0] for b in r["boxes"]})
        if not present:
            continue
        score = Counter()
        for a in present:
            for b, c in cooc[a].items():
                if b not in present:
                    score[b] += c
        adv = [b for b, _ in score.most_common(3)]
        pres = rng.sample(present, min(3, len(present)))
        for c, g in [(c, 1) for c in pres] + [(c, 0) for c in adv]:
            f.write(json.dumps({"image_id": r["image_id"], "file": r["file"], "cid": c,
                                "concept": name_of[c], "gold": g, "neg_type": "adversarial" if g == 0 else None}) + "\n"); n += 1
print("queries", n, "images", len(dev))
