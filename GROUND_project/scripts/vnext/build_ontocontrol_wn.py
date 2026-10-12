"""OntoControl-WordNet (pre-registered 2026-10-12): a REAL third-party ontology with user edits and exhaustively verified negatives.
Leaves: the 80 COCO classes (79 with a WordNet synset via LVIS; 'hot dog' excluded from WordNet ancestry). Categories: every WordNet hypernym synset
(depth >= 4) that covers >= 2 COCO leaves and <= 20, named by its first lemma, excluding names that are themselves COCO classes.
User ontology = WordNet with EDITS on 15 categories with >= 3 members: remove min(2, n-1) members, add 1-2 foreign COCO classes (a real organisation
re-scoping familiar words). Other categories keep their WordNet meaning. Images/questions: the SAME DEV (150) and TEST (300) images as
OntoControl-COCO (gold from exhaustive COCO instances), so leaf evidence is reused. Per image up to 6 yes + 6 no; edited categories favour
prior-conflict cases (removed member only -> gold no; added member only -> gold yes).
Writes ontocontrol/user_ontology_wn.json, control_ontology_wn.json (unedited WordNet), {dev,test}_{user,control}_wn.jsonl, WN_REPORT.json."""
import json, os, random, zipfile, collections
from nltk.corpus import wordnet as wn
D = os.environ["GROUND_DATA"]; W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
rng = random.Random(20261013)
lv = json.loads(zipfile.ZipFile(f"{D}/lvis/lvis_v1_val.json.zip").read("lvis_v1_val.json")); lvn = {c["name"]: c for c in lv["categories"]}
c2l = json.load(open(W + "/ontocontrol_lvis/coco2lvis.json"))          # COCO name -> LVIS display name
disp2raw = {c["name"].replace("_", " ").replace(" (", " (").strip(): c["name"] for c in lv["categories"]}
import re
def raw(d):
    for c in lv["categories"]:
        if re.sub(r"_\((.*?)\)", r" (\1)", c["name"]).replace("_", " ") == d: return c
syn = {}
for coco, d in c2l.items():
    c = raw(d)
    try: syn[coco] = wn.synset(c["synset"])
    except Exception: pass
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
anc = collections.defaultdict(set)
for coco, s in syn.items():
    for path in s.hypernym_paths():
        for h in path[:-1]: anc[h].add(coco)
cats = {}
for h, m in sorted(anc.items(), key=lambda x: x[0].name()):
    nm = h.lemma_names()[0].replace("_", " ")
    if h.min_depth() >= 4 and 2 <= len(m) <= 20 and nm not in COCO and nm not in cats: cats[nm] = {"family": "WN", "synset": h.name(), "members": sorted(m)}
CT = {k: {"family": "WN", "rules": [{"type": "union", "of": v["members"], "note": "WordNet members"}], "members": v["members"], "synset": v["synset"]} for k, v in cats.items()}
U = json.loads(json.dumps(CT))
for k in rng.sample(sorted(k for k in cats if len(cats[k]["members"]) >= 3), 15):
    true = cats[k]["members"]; rem = rng.sample(true, min(2, len(true) - 1)); add = rng.sample([c for c in COCO if c not in true], rng.choice([1, 2]))
    U[k] = {"family": "WNedit", "synset": cats[k]["synset"], "rules": [{"type": "union", "of": true, "note": "standard (WordNet) members"}, {"type": "remove", "of": rem}, {"type": "add", "of": add}],
            "members": sorted((set(true) - set(rem)) | set(add)), "removed": rem, "added": add, "standard": true}
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; gold = collections.defaultdict(set)
for a in inst["annotations"]: gold[a["image_id"]].add(cn[a["category_id"]])
def qs_for(split, onto, kind):
    imgs = {}
    for l in open(f"{O}/{split}_user.jsonl"): q = json.loads(l); imgs[q["image_id"]] = q["file"]
    out = []
    for iid, fn in sorted(imgs.items()):
        rr = random.Random(iid); P = gold[iid]; ys, ns, cf = [], [], []
        for k, d in onto.items():
            g = bool(set(d["members"]) & P); conflict = False
            if d["family"] == "WNedit": conflict = (not g and bool(set(d["removed"]) & P)) or (g and not (set(d["standard"]) & P))
            rec = {"image_id": iid, "file": fn, "category": k, "family": d["family"], "gold": g, "conflict": conflict, "members_present": sorted(set(d["members"]) & P)}
            (cf if conflict else (ys if g else ns)).append(rec)
        rr.shuffle(ys); rr.shuffle(ns); k_ = min(6, len(ys), len(ns)); out += cf + ys[:k_] + ns[:k_]
    return out
rep = {"n_categories": len(cats), "n_edited": sum(d["family"] == "WNedit" for d in U.values()), "coco_without_synset": sorted(set(COCO) - set(syn)),
       "example_categories": {k: cats[k]["members"] for k in list(cats)[:8]}}
for split in ("dev", "test"):
    for kind, onto in (("user", U), ("control", CT)):
        q = qs_for(split, onto, kind)
        with open(f"{O}/{split}_{kind}_wn.jsonl", "w") as f:
            for x in q: f.write(json.dumps(x) + "\n")
        rep[f"{split}_{kind}"] = {"n_q": len(q), "yes": sum(x["gold"] for x in q), "conflict": sum(x["conflict"] for x in q), "by_family": dict(collections.Counter(x["family"] for x in q))}
json.dump(U, open(f"{O}/user_ontology_wn.json", "w"), indent=1); json.dump(CT, open(f"{O}/control_ontology_wn.json", "w"), indent=1)
json.dump(rep, open(f"{O}/WN_REPORT.json", "w"), indent=1); print(json.dumps(rep, indent=1))
