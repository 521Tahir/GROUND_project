"""OntoControl-LVIS v2 (pre-registered 2026-10-12, federated-safe; v1 produced 1 determinable negative in 450 images because LVIS labels are
federated, see BUILD_REPORT_v1 note). All rules fixed before any model is run.
Leaves V: LVIS v1 categories of frequency 'f'/'c' (866 long-tail classes). Images: LVIS v1 val images that are COCO val2017 images (not in any GROUND
training split); 150 DEV + 300 TEST, disjoint, fixed seed.
Verified status per image: PRESENT = LVIS-annotated; ABSENT = LVIS neg_category_ids, or COCO-mapped leaf that COCO's exhaustive labels mark absent.
Question families (every question carries the user definition it must obey; gold is always determined by verified leaves):
  L1  custom category: 'wug' := union of k in {2,3,4} verified leaves, >= 1 LVIS-only (non-COCO) leaf.  yes: >= 1 member present; no: all absent.
  L2  custom category of custom categories (depth 2): 'dax' := union of two L1-style definitions.
  LC  name-prior CONFLICT: the category is NAMED after a leaf whose truth contradicts the definition:
        conflict-no : name = a PRESENT leaf r; members = 2-3 verified-ABSENT leaves (r excluded)  -> gold no  (prior says yes)
        conflict-yes: name = an ABSENT leaf a; members = 1 PRESENT leaf + 1-2 absent leaves (a excluded) -> gold yes (prior says no)
  W   real WordNet 3.0 hierarchy (third-party ontology): fixed categories = hypernym synsets covering 3-15 leaves of V, named by their first lemma.
      Included only when determined (in practice: yes when a member is present).  Reported separately as recall on the real hierarchy.
Per image: up to 3 L1 yes + 3 L1 no, 1 L2 yes + 1 L2 no, 2 conflict-no + 2 conflict-yes, up to 3 W.
Writes ontocontrol_lvis/{dev,test}_user.jsonl (each line: definition 'members', 'rules', 'name'), wordnet_categories.json, images.json, leaves.json,
coco2lvis.json, BUILD_REPORT.json."""
import json, os, random, zipfile, collections, re
from nltk.corpus import wordnet as wn
D = os.environ["GROUND_DATA"]; W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol_lvis"; os.makedirs(O, exist_ok=True)
rng = random.Random(20261012)
lv = json.loads(zipfile.ZipFile(f"{D}/lvis/lvis_v1_val.json.zip").read("lvis_v1_val.json"))
cats = {c["id"]: c for c in lv["categories"]}
def disp(n): return re.sub(r"_\((.*?)\)", r" (\1)", n).replace("_", " ")
V = {c["id"]: disp(c["name"]) for c in lv["categories"] if c["frequency"] in ("f", "c")}; names = sorted(V.values()); assert len(set(names)) == len(V)
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: ci = json.loads(z.read("annotations/instances_val2014.json"))
coco_names = {c["id"]: c["name"] for c in ci["categories"]}; coco_pos = collections.defaultdict(set)
for a in ci["annotations"]: coco_pos[a["image_id"]].add(coco_names[a["category_id"]])
coco_imgs = {im["id"] for im in ci["images"]}
lv_by_syn = {}
for c in lv["categories"]:
    for s in [c["name"]] + c.get("synonyms", []): lv_by_syn.setdefault(s.lower().replace(" ", "_"), c["id"])
ALIAS = {"tv": "television_set", "couch": "sofa", "potted plant": "flowerpot", "hair drier": "hair_dryer", "cell phone": "cellular_telephone", "sports ball": "ball",
         "wine glass": "wineglass", "fire hydrant": "fireplug", "remote": "remote_control", "mouse": "mouse_(computer_equipment)", "laptop": "laptop_computer",
         "keyboard": "computer_keyboard", "microwave": "microwave_oven", "skis": "ski", "bus": "bus_(vehicle)", "train": "train_(railroad_vehicle)", "tie": "necktie",
         "orange": "orange_(fruit)", "donut": "doughnut", "car": "car_(automobile)"}
coco2lv = {}
for n in coco_names.values():
    k = ALIAS.get(n, n.replace(" ", "_"))
    if k in lv_by_syn and lv_by_syn[k] in V: coco2lv[n] = V[lv_by_syn[k]]
COCO_LEAVES = set(coco2lv.values())
pos = collections.defaultdict(set)
for a in lv["annotations"]: pos[a["image_id"]].add(a["category_id"])
imgs = [im for im in lv["images"] if "val2017" in im["coco_url"] and im["id"] in coco_imgs and pos[im["id"]] & set(V)]
def status(im):
    P = {V[c] for c in pos[im["id"]] if c in V}; A = {V[c] for c in im["neg_category_ids"] if c in V} | {l for n, l in coco2lv.items() if n not in coco_pos[im["id"]]}
    return P, A - P
# real WordNet hierarchy (fixed, third-party)
def _syn(s):
    try: return wn.synset(s)
    except Exception: return None
anc = collections.defaultdict(set)
for cid in V:
    s = _syn(cats[cid]["synset"])
    if s is None: continue
    for path in s.hypernym_paths():
        for h in path[:-1]: anc[h].add(V[cid])
cand = sorted([(h, m) for h, m in anc.items() if 3 <= len(m) <= 15 and h.lemma_names()[0].replace("_", " ") not in set(names) and h.min_depth() >= 4], key=lambda x: x[0].name())
rng.shuffle(cand); WN, used = {}, set()
for h, m in cand:
    nm = h.lemma_names()[0].replace("_", " ")
    if nm in used: continue
    used.add(nm); WN[nm] = {"synset": h.name(), "members": sorted(m)}
    if len(WN) >= 40: break
NONCE = ["wug", "dax", "blicket", "fep", "toma", "zorp", "kiki", "bouba", "glorp", "snib", "vimble", "trelk", "plonk", "quiv", "mork", "yerk", "drane", "fosh", "gleep", "hux", "jabe", "klon", "norf", "prell", "skee"]
def q(im, fam, name, members, gold, rules, conflict=False, extra=None):
    return {"image_id": im["id"], "file": f"COCO_val2014_{im['id']:012d}.jpg", "category": name, "family": fam, "gold": gold, "conflict": conflict,
            "members": sorted(members), "rules": rules, **(extra or {})}
def image_questions(im):
    P, A = status(im); rr = random.Random(im["id"]); out = []
    Pl, Al = sorted(P), sorted(A); Pn, An = [x for x in Pl if x not in COCO_LEAVES], [x for x in Al if x not in COCO_LEAVES]
    def l1(yes):
        for _ in range(50):
            k = rr.choice([2, 3, 4]); anchor = rr.choice(Pn if yes else An) if (Pn if yes else An) else None
            if anchor is None: return None
            pool = [x for x in (Pl + Al if yes else Al) if x != anchor]
            if len(pool) < k - 1: return None
            m = [anchor] + rr.sample(pool, k - 1)
            if (yes and set(m) & P) or (not yes and set(m) <= A): return m
        return None
    for yes in (True, False):
        for _ in range(3):
            m = l1(yes)
            if m: n = rr.choice(NONCE); out.append(q(im, "L1", n, m, yes, [{"type": "union", "of": m}]))
        a, b = l1(yes), l1(False)
        if a and b: n = rr.choice(NONCE); out.append(q(im, "L2", n, set(a) | set(b), yes, [{"type": "union", "of": ["(" + ", ".join(a) + ")", "(" + ", ".join(b) + ")"]}]))
    for _ in range(2):      # conflict-no: named after a present leaf, members absent
        if Pl and len(Al) >= 3:
            r = rr.choice(Pl); m = rr.sample(Al, rr.choice([2, 3])); out.append(q(im, "LC", r, m, False, [{"type": "union", "of": m}], True, {"named_after": r}))
    for _ in range(2):      # conflict-yes: named after an absent leaf, one present member
        if Pl and len(Al) >= 3:
            a = rr.choice(Al); m = [rr.choice(Pl)] + rr.sample([x for x in Al if x != a], rr.choice([1, 2])); out.append(q(im, "LC", a, m, True, [{"type": "union", "of": m}], True, {"named_after": a}))
    wq = []
    for nm, d in WN.items():
        mem = set(d["members"])
        if mem & P: wq.append(q(im, "W", nm, mem, True, [{"type": "wordnet", "synset": d["synset"]}]))
        elif mem <= A: wq.append(q(im, "W", nm, mem, False, [{"type": "wordnet", "synset": d["synset"]}]))
    rr.shuffle(wq); out += wq[:3]
    return out
rng.shuffle(imgs); dev_imgs, test_imgs = imgs[:150], imgs[150:450]
rep = {"v1_note": "fixed-ontology v1 yielded 1 determinable negative over 450 images (federated labels); replaced by per-question definitions",
       "n_leaves": len(V), "n_coco_mapped": len(coco2lv), "unmapped_coco": sorted(set(coco_names.values()) - set(coco2lv)), "n_wordnet_categories": len(WN), "image_pool": len(imgs)}
for split, ims in (("dev", dev_imgs), ("test", test_imgs)):
    qs = [x for im in ims for x in image_questions(im)]
    with open(f"{O}/{split}_user.jsonl", "w") as f:
        for x in qs: f.write(json.dumps(x) + "\n")
    rep[split] = {"n_q": len(qs), "yes": sum(x["gold"] for x in qs), "conflict": sum(x["conflict"] for x in qs), "by_family": dict(collections.Counter(x["family"] for x in qs)),
                  "by_family_yes": dict(collections.Counter(x["family"] for x in qs if x["gold"])), "images": len({x["image_id"] for x in qs}),
                  "leaves_needed_per_image": round(sum(len({m for x in qs if x["image_id"] == im["id"] for m in x["members"]}) for im in ims) / len(ims), 1),
                  "frac_members_non_coco": round(sum(1 for x in qs for m in x["members"] if m not in COCO_LEAVES) / sum(len(x["members"]) for x in qs), 3)}
json.dump(WN, open(f"{O}/wordnet_categories.json", "w"), indent=1); json.dump({"dev": [i["id"] for i in dev_imgs], "test": [i["id"] for i in test_imgs]}, open(f"{O}/images.json", "w"))
json.dump(names, open(f"{O}/leaves.json", "w")); json.dump(coco2lv, open(f"{O}/coco2lvis.json", "w"), indent=1)
json.dump(rep, open(f"{O}/BUILD_REPORT.json", "w"), indent=1); print(json.dumps(rep, indent=1))
