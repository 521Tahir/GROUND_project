"""E19-crossdomain (Table XVII): medical-domain T-Box for VQA-RAD / SLAKE.

UMLS requires a licence that this project does not hold, so the domain ontology is
compiled from openly released sources only:
  * SLAKE's knowledge graph (KG/en_organ.csv, en_organ_rel.csv, en_disease.csv):
    organs, "belong to" organ-system relations, diseases with their location;
  * SLAKE TRAIN-split detection labels (organs and abnormalities with boxes);
  * finding phrases mined from VQA-RAD TRAIN existence questions ("is there <X>")
    on images that do NOT occur in the VQA-RAD test split (202/203 test images also
    appear in train, so rows on those images are excluded everywhere).
Nothing is read from either test split.

Structure (EL):  C ⊑ D, C ⊓ D ⊑ ⊥, C ⊑ ∃r.D with r ∈ {part_of, located_in}.
Visual concepts sit under "physical entity" so the existing claim-path mask
(ground/modules/evidence.py PHYSICAL_ROOTS) applies unchanged; imaging modality
and plane sit under "abstraction" (never claimable).

usage: python scripts/build_med_tbox.py --out $GROUND_DATA/ontology_med
"""
import argparse, collections, csv, hashlib, json, os, re, sys
from pathlib import Path

sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
from ground.ontology.store import TBox

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--holdout-frac", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min-freq", type=int, default=2)
args = ap.parse_args()
D = Path(os.environ["GROUND_DATA"]) / "medvqa"
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

concepts, c2i, sub, disj, role_ax = [], {}, set(), set(), set()
ROLES = ["part_of", "located_in"]


def norm(s):
    s = s.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 >]", " ", s)).strip()


def C(name):
    n = norm(name)
    if not n:
        return None
    if n not in c2i:
        c2i[n] = len(concepts); concepts.append(n)
    return c2i[n]


def isa(a, b):
    a, b = C(a), C(b)
    if a is not None and b is not None and a != b:
        sub.add((a, b))


# -- upper level -------------------------------------------------------------
for a, b in [("anatomical structure", "physical entity"), ("organ", "anatomical structure"),
             ("organ system", "anatomical structure"), ("body region", "anatomical structure"),
             ("abnormality", "physical entity"), ("lesion", "abnormality"),
             ("tumor", "lesion"), ("disease", "abnormality"),
             ("imaging modality", "abstraction"), ("image plane", "abstraction")]:
    isa(a, b)
for m in ("ct", "mri", "x ray"):
    isa(m, "imaging modality")
for p in ("transverse plane", "coronal plane", "sagittal plane"):
    isa(p, "image plane")

# -- SLAKE knowledge graph -----------------------------------------------------
def rows(fn):
    with open(D / "slake" / "KG" / fn, encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("#")
            if len(p) >= 3:
                yield p[0], p[1], "#".join(p[2:])

systems, organs = set(), set()
for h, rel, t in rows("en_organ_rel.csv"):
    if rel.strip() == "belong to":
        isa(t, "organ system"); systems.add(norm(t))
        isa(h, "organ"); organs.add(norm(h))
        role_ax.add((C(h), 0, C(t)))                       # organ ⊑ ∃part_of.system
for h, rel, t in rows("en_organ.csv"):
    if norm(h) not in systems:
        isa(h, "organ"); organs.add(norm(h))
for h, rel, t in rows("en_disease.csv"):
    isa(h, "disease")
    if rel.strip() == "location":
        for loc in re.split(r"[,;/]| and ", t):
            if norm(loc) and len(norm(loc)) > 2:
                isa(loc, "body region") if norm(loc) not in organs else None
                role_ax.add((C(h), 1, C(loc)))                # disease ⊑ ∃located_in.region

# -- SLAKE TRAIN detections (organs / abnormalities) and locations --------------
ABN_HINT = ("cancer", "tumor", "edema", "nodule", "mass", "effusion", "pneumo",
            "atelectasis", "cardiomegaly", "infiltrate")
train = json.load(open(D / "slake" / "train.json"))
train_imgs = {r["img_name"].split("/")[0] for r in train}
det_labels = collections.Counter()
for im in sorted(train_imgs):
    p = D / "slake" / "imgs" / im / "detection.json"
    if p.exists():
        for o in json.load(open(p)):
            det_labels.update(o.keys())
for lab in det_labels:
    n = norm(lab)
    if any(k in n for k in ABN_HINT):
        isa(n, "tumor" if ("tumor" in n or "cancer" in n) else
            "lesion" if n in ("nodule", "mass") else "abnormality")
        for org in organs | {"brain", "liver", "lung"}:
            if org and re.search(rf"\b{re.escape(org)}\b", n):
                role_ax.add((C(n), 1, C(org)))
    else:
        base = re.sub(r"^(left|right) ", "", n)
        isa(base, "organ"); organs.add(base)
        if base != n:
            isa(n, base)                                      # left lung ⊑ lung
for r in train:
    if r.get("q_lang") == "en" and r.get("location"):
        isa(r["location"], "body region")

# -- VQA-RAD TRAIN existence phrases (images not in test) ------------------------
import pandas as pd
R = D / "vqa_rad" / "data"
tr = pd.read_parquet(next(R.glob("train-*.parquet")))
te = pd.read_parquet(next(R.glob("test-*.parquet")))
h = lambda b: hashlib.md5(b["bytes"]).hexdigest()
test_h = set(te.image.map(h))
tr = tr[~tr.image.map(h).isin(test_h)]
pat = re.compile(r"^(?:is|are) there (?:any |an |a |evidence of (?:an |a )?|signs? of )?(.+?)(?: present| visible| seen| in .*| on .*| of the .*| within .*)?\??$")
phr = collections.Counter()
for q in tr.question:
    m = pat.match(norm(q))
    if m:
        ph = m.group(1).strip()
        if 2 < len(ph) <= 30 and len(ph.split()) <= 3:
            phr[ph] += 1
mined = [p for p, k in phr.items() if k >= args.min_freq]
for ph in mined:
    if ph in c2i:
        continue
    isa(ph, "organ" if ph in organs else "abnormality")

# -- disjointness ---------------------------------------------------------------
top = ["anatomical structure", "abnormality"]
disj.add((c2i["anatomical structure"], c2i["abnormality"]))
disj.add((c2i["physical entity"], c2i["abstraction"]))
for a, b in [("ct", "mri"), ("ct", "x ray"), ("mri", "x ray"),
             ("transverse plane", "coronal plane"), ("transverse plane", "sagittal plane"),
             ("coronal plane", "sagittal plane")]:
    disj.add((c2i[a], c2i[b]))
base_organs = sorted(o for o in organs if not o.startswith(("left ", "right ")))
for i, a in enumerate(base_organs):
    for b in base_organs[i + 1:]:
        if a in b or b in a:                                  # brain / brain stem: part-whole
            continue
        disj.add((c2i[a], c2i[b]))

# -- assemble, validate, subtree partition, holdout ------------------------------
sub_l = sorted(sub); disj_l = sorted(disj)
role_l = sorted(x for x in role_ax if None not in x)
par = collections.defaultdict(set)
for a, b in sub_l:
    par[a].add(b)
def top_branch(c, seen=()):
    ps = par.get(c)
    if not ps:
        return c
    p = sorted(ps)[0]
    return c if p in (c2i["physical entity"], c2i["abstraction"]) else top_branch(p)
branches = sorted({top_branch(i) for i in range(len(concepts))})
bid = {b: k % 32 for k, b in enumerate(branches)}
subtree_of = [bid[top_branch(i)] for i in range(len(concepts))]
visual = [n for n in concepts if n not in ("physical entity", "abstraction")]
tb = TBox(concepts, ROLES, sub_l, disj_l, role_l, subtree_of,
          {"source": "SLAKE KG + SLAKE train detections + VQA-RAD train (test images excluded)",
           "umls": "not used (licence)", "protect_names": visual,
           "protect_top": len(concepts)})
stats = tb.validate()
tb.save(out / "tbox_full.json")
trn, held = tb.split_holdout(args.holdout_frac, args.seed)
trn.save(out / "tbox_train.json"); held.save(out / "tbox_held.json")
summary = {"n_concepts": len(concepts), "n_sub": len(tb.sub), "n_disj": len(tb.disj),
           "n_role": len(tb.role_ax), "validate": stats, "n_organs": len(organs),
           "n_detection_labels": len(det_labels), "n_mined_vqarad_phrases": len(mined),
           "vqarad_train_rows_used": int(len(tr)), "held": {"sub": len(held.sub),
           "disj": len(held.disj), "role": len(held.role_ax)}}
json.dump(summary, open(out / "build_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
