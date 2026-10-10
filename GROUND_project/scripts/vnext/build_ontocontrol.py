"""OntoControl benchmark: does a model obey a USER-SPECIFIED ontology it could not have learned?
Images: DEV pool (development) and CONF pool (untouched, final test) from the V2 split; gold leaf presence from COCO instances_train2014.
User ontology U (fixed seed 20261010): 
  F1 nonce depth-1:  Q := union of k COCO classes, k in {2,3,5,8}                         (12 categories)
  F2 nonce depth-2:  Q := union of two F1 categories + one COCO class                         (6)
  F3 nonce depth-3:  Q := union of one F2 and one F1 category                                 (4)
  F4 altered real:   real supercategory word (animal, vehicle, food, furniture, electronic, kitchenware, sports equipment)
                     with its COCO members minus 1-2 removed members plus 1-2 foreign added members   (7)
  F5 real control:   the same words with their unaltered COCO supercategory members               (7, a SEPARATE ontology instance)
Each category is stored both as RULES (as a user writes them) and COMPILED (closure over COCO leaves).
Questions: per image up to 6 positives + 6 negatives over F1-F4 (and F5 separately), favouring CONFLICT cases for F4
(image contains a removed member and no other member -> gold NO; image contains an added foreign member and no true member -> gold YES)."""
import json, os, random, sys, zipfile, collections
D = os.environ["GROUND_DATA"]; W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z")
SPL = json.load(open("/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/splits/image_splits.json"))
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cat = {c["id"]: c["name"] for c in inst["categories"]}; sup = collections.defaultdict(list)
for c in inst["categories"]: sup[c["supercategory"]].append(c["name"])
files = {im["id"]: im["file_name"] for im in inst["images"]}; gold = collections.defaultdict(set)
for a in inst["annotations"]: gold[a["image_id"]].add(cat[a["category_id"]])
COCO = sorted(cat.values()); OSEED = int(os.environ.get("OC_ONTO_SEED", "20261010")); SFX = os.environ.get("OC_SUFFIX", ""); rng = random.Random(OSEED)
NONCE = ["wug", "dax", "blicket", "fep", "toma", "zorp", "kiki", "bouba", "glorp", "snib", "vimble", "trelk", "plonk", "quiv", "mork", "yerk", "drane", "fosh", "gleep", "hux", "jabe", "klon", "norf", "prell", "skee"]
rng.shuffle(NONCE); U = {}
def add(name, fam, rules, compiled, extra=None): U[name] = {"family": fam, "rules": rules, "members": sorted(compiled), **(extra or {})}
f1 = []
for i, k in enumerate([2, 3, 5, 8] * 3):
    n = NONCE.pop(); m = rng.sample(COCO, k); add(n, "F1", [{"type": "union", "of": m}], m); f1.append(n)
f2 = []
for i in range(6):
    n = NONCE.pop(); a, b = rng.sample(f1, 2); c = rng.choice(COCO); comp = set(U[a]["members"]) | set(U[b]["members"]) | {c}
    add(n, "F2", [{"type": "union", "of": [a, b, c]}], comp); f2.append(n)
for i in range(4):
    n = NONCE.pop(); a = rng.choice(f2); b = rng.choice(f1); comp = set(U[a]["members"]) | set(U[b]["members"])
    add(n, "F3", [{"type": "union", "of": [a, b]}], comp)
REAL = {"animal": "animal", "vehicle": "vehicle", "food": "food", "furniture": "furniture", "electronic": "electronic", "kitchenware": "kitchen", "sports equipment": "sports"}
CTRL = {}
for word, sc in REAL.items():
    true = sorted(sup[sc]); rem = rng.sample(true, min(2, len(true) - 1)); foreign = rng.sample([c for c in COCO if c not in true], 2)
    comp = (set(true) - set(rem)) | set(foreign)
    add(word, "F4", [{"type": "union", "of": true, "note": "standard members"}, {"type": "remove", "of": rem}, {"type": "add", "of": foreign}], comp, {"removed": rem, "added": foreign, "standard": true})
    CTRL[word] = {"family": "F5", "rules": [{"type": "union", "of": true}], "members": true}
def questions(img_ids, onto, nq=6, conflict=True):
    out = []
    for iid in img_ids:
        g = gold.get(iid, set())
        if not g: continue
        pos = [q for q, d in onto.items() if set(d["members"]) & g]; neg = [q for q, d in onto.items() if not set(d["members"]) & g]
        conf_pos = [q for q in pos if onto[q]["family"] == "F4" and not (set(onto[q]["standard"]) & g)]        # only an ADDED member present
        conf_neg = [q for q in neg if onto[q]["family"] == "F4" and (set(onto[q]["removed"]) & g)]              # a REMOVED member present
        r = random.Random(iid); sel_p = conf_pos[:2] + r.sample([q for q in pos if q not in conf_pos], min(nq - len(conf_pos[:2]), len([q for q in pos if q not in conf_pos])))
        sel_n = conf_neg[:2] + r.sample([q for q in neg if q not in conf_neg], min(nq - len(conf_neg[:2]), len([q for q in neg if q not in conf_neg])))
        for q in sel_p + sel_n:
            d = onto[q]; out.append({"image_id": iid, "file": files[iid], "category": q, "family": d["family"], "gold": q in pos,
                                     "conflict": (q in conf_pos or q in conf_neg), "members_present": sorted(set(d["members"]) & g)})
    return out
os.makedirs(f"{W}/ontocontrol", exist_ok=True)
json.dump(U, open(f"{W}/ontocontrol/user_ontology{SFX}.json", "w"), indent=1); json.dump(CTRL, open(f"{W}/ontocontrol/control_ontology{SFX}.json", "w"), indent=1)
rs = random.Random(7); dev = [i for i in SPL["dev_pool"] if i in files]; conf = [i for i in SPL["conf_pool"] if i in files]; rs.shuffle(dev); rs.shuffle(conf)
for name, ids, n in (("dev", dev, 150), ("test", conf, 300)):
    qs = questions(ids[:n], U); qc = questions(ids[:n], CTRL, nq=3, conflict=False)
    with open(f"{W}/ontocontrol/{name}_user{SFX}.jsonl", "w") as f: [f.write(json.dumps(q) + "\n") for q in qs]
    with open(f"{W}/ontocontrol/{name}_control{SFX}.jsonl", "w") as f: [f.write(json.dumps(q) + "\n") for q in qc]
    c = collections.Counter((q["family"], q["gold"], q["conflict"]) for q in qs)
    print(name, "images", len({q['image_id'] for q in qs}), "user questions", len(qs), "control questions", len(qc), sorted(c.items()))
print("categories", collections.Counter(d["family"] for d in U.values()))
print("example F4:", json.dumps(U["animal"])[:400]); print("example F2:", [ (k, v["rules"]) for k, v in U.items() if v["family"] == "F2"][0])
