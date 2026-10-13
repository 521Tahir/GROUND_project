"""GROUND V2 held-out benchmarks on FRESH images (design frozen 2026-10-13 before any model is run on these images).
Images: COCO val2014 images with exhaustive instance labels that appear in no other GROUND / OntoControl / POPE / CHAIR / AMBER artefact
(exclusion list = every 12-digit COCO id found under the results and data directories, plus the OntoControl splits), split by a hash of the id
into DEV (200) and the frozen confirmatory TEST (400).

(1) Retail (M5): the Google Product Taxonomy, official versions 2015-02-19, 2019-07-10, 2021-09-21 (unmodified downloads). A taxonomy node maps
    to a COCO class iff its FULL name, lower-cased and singularised (ies->y, es->'', s->''), equals the COCO name or one of that class's LVIS
    synonyms (an independent published resource); the class 'person' is excluded (not a product); ambiguous names are skipped. No LLM, no manual
    alias. Concepts: taxonomy nodes with >= 2 mapped descendants, defined as the union of their children (the taxonomy's own structure and names).
    Every such concept also contains product types that map to no COCO class: its status is PARTIAL.
    Two readings are evaluated: CLOSED (the task explicitly restricts each category to its groundable product types; gold = any member present)
    and OPEN (the full category; correct output = YES with a witness, otherwise UNKNOWN, never NO).
(2) Bool-V2 (M9): a NEW formula population, independent of o1-Bool: operands are o2 user concepts, WordNet categories and COCO leaves (never
    o1 concepts); templates with larger formulas, multiple negations, nesting depth up to 3, repeated/overlapping operands and formula reuse.
    Formula templates are split into DEV templates and held-out TEST templates (TEST formula structures never appear on DEV).
Gold from COCO val2014 exhaustive labels. Writes ontocontrol/v2/*."""
import json, os, re, zipfile, hashlib, random, collections
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"; OUT = O + "/v2"; os.makedirs(OUT, exist_ok=True)
D = "/ceph_data/tahirahmad/GROUND_v2/data"; G = D + "/gpt_taxonomy"
VERS = {"2015": "snap_20150611104220.txt", "2019": "snap_20190810151107.txt", "2021": "taxonomy-with-ids.en-US.current.txt"}
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_val2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; COCO = sorted(cn.values()); GOLD = collections.defaultdict(set); fname = {}
for im in inst["images"]: fname[im["id"]] = im["file_name"]
for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
used = set(int(x) for x in open(os.environ["OC_USED_IDS"]).read().split()) if os.environ.get("OC_USED_IDS") else set()
for f in os.listdir(O):
    if f.endswith(".jsonl"):
        for l in open(f"{O}/{f}"):
            try: used.add(int(json.loads(l)["image_id"]))
            except Exception: pass
cand = sorted(i for i in fname if i not in used and len(GOLD[i]) >= 2)
split = {i: ("test" if int(hashlib.sha1(f"v2heldout|{i}".encode()).hexdigest(), 16) % 3 else "dev") for i in cand}
rng = random.Random("v2-heldout-images-20261013"); IM = {}
for sp, n in (("dev", 200), ("test", 400)):
    pool = [i for i in cand if split[i] == sp]; rng.shuffle(pool); IM[sp] = sorted(pool[:n])
json.dump({"dev": IM["dev"], "test": IM["test"], "file": {str(i): fname[i] for i in IM["dev"] + IM["test"]}, "n_excluded_ids": len(used)}, open(f"{OUT}/images.json", "w"))
def rec(i, sp, cat, fam, g, **kw): return dict({"image_id": i, "file": fname[i], "zip": "val2014", "category": cat, "family": fam, "gold": g, "conflict": False}, **kw)
# ---------------- (1) Retail ----------------
c2l = json.load(open(W + "/ontocontrol_lvis/coco2lvis.json"))
with zipfile.ZipFile(f"{D}/lvis/lvis_v1_val.json.zip") as z: cats = json.loads(z.read("lvis_v1_val.json"))["categories"]
syn = {c["name"]: [s.replace("_", " ").lower() for s in c["synonyms"]] for c in cats}; look = collections.defaultdict(set)
for coco, l in c2l.items():
    if coco == "person": continue
    for s in set(syn.get(l.replace(" ", "_"), [])) | {coco}: look[s].add(coco)
def norms(s):
    s = s.lower().strip(); out = {s}
    if s.endswith("ies"): out.add(s[:-3] + "y")
    if s.endswith("es"): out.add(s[:-2])
    if s.endswith("s"): out.add(s[:-1])
    return out
rep = {"images": {k: len(v) for k, v in IM.items()}, "excluded_ids": len(used)}
for v, f in VERS.items():
    T = {}
    for l in open(f"{G}/{f}"):
        if l.startswith("#") or not l.strip(): continue
        i, p = l.rstrip("\n").split(" - ", 1); T[" > ".join(p.split(" > "))] = p.split(" > ")
    own = {}
    for k, p in T.items():
        hits = set()
        for n in norms(p[-1]):
            if n in look and len(look[n]) == 1: hits |= look[n]
        own[k] = sorted(hits)
    children = collections.defaultdict(set); desc = collections.defaultdict(set)
    for k, p in T.items():
        if len(p) > 1: children[" > ".join(p[:-1])].add(k)
        for d in range(1, len(p) + 1):
            if own[k]: desc[" > ".join(p[:d])] |= set(own[k])
    cons = {k: s for k, s in desc.items() if len(s) >= 2}
    nm = collections.Counter(T[k][-1] for k in cons); name = {k: T[k][-1] if nm[T[k][-1]] == 1 else f"{T[k][-1]} ({T[k][-2]})" for k in cons}
    onto = {}
    for k in cons:
        ops = sorted({name[c] for c in children.get(k, ()) if c in cons} | {l for c in children.get(k, ()) if c not in cons for l in desc.get(c, set())} | set(own[k]))
        onto[name[k]] = {"family": "RETAIL", "path": k, "rules": [{"type": "union", "of": ops}], "members": sorted(cons[k]), "status": "partial", "depth": len(T[k])}
    json.dump(onto, open(f"{OUT}/user_ontology_retail_{v}.json", "w"), indent=1)
    for sp in ("dev", "test"):
        out = []
        for i in IM[sp]:
            ys = [rec(i, sp, k, "RETAIL", True, depth=c["depth"]) for k, c in onto.items() if set(c["members"]) & GOLD[i]]
            ns = [rec(i, sp, k, "RETAIL", False, depth=c["depth"]) for k, c in onto.items() if not set(c["members"]) & GOLD[i]]
            r_ = random.Random(f"retail|{v}|{i}"); r_.shuffle(ys); r_.shuffle(ns); m = min(3, len(ys), len(ns)); out += ys[:m] + ns[:m]
        with open(f"{OUT}/{sp}_user_retail_{v}.jsonl", "w") as fh:
            for x in out: fh.write(json.dumps(x) + "\n")
        rep[f"retail_{v}_{sp}"] = {"questions": len(out), "concepts": len(onto), "images_with_questions": len({x["image_id"] for x in out})}
    rep[f"retail_{v}_concepts"] = {k: c["members"] for k, c in onto.items()}
# ---------------- (2) Bool-V2 ----------------
U2 = json.load(open(f"{O}/user_ontology_o2.json")); UW = json.load(open(f"{O}/user_ontology_wn.json"))
def leaves(c): return set(U2[c]["members"]) if c in U2 else set(UW[c]["members"]) if c in UW else {c}
POOL = sorted(set(U2) | {k for k, v in UW.items() if v["family"] == "WN"} | set(COCO) - {"person"})
def ev(phi, P, S):
    k = next(iter(phi))
    if k == "has": return bool(leaves(phi["has"]) & P)
    if k == "not": return not ev(phi["not"], P, S)
    if k == "and": return all(ev(x, P, S) for x in phi["and"])
    if k == "or": return any(ev(x, P, S) for x in phi["or"])
    if k == "scene": return ev(S[phi["scene"]]["formula"], P, S)
def has(x): return {"has": x}
TEMPL = {   # template id -> (split, builder over operands a..e, scene list)
    "T1": ("dev", lambda o, S: {"and": [has(o[0]), has(o[1])]}),
    "T2": ("dev", lambda o, S: {"and": [has(o[0]), {"not": has(o[1])}]}),
    "T3": ("dev", lambda o, S: {"or": [{"and": [has(o[0]), has(o[1])]}, has(o[2])]}),
    "T4": ("test", lambda o, S: {"and": [has(o[0]), {"not": has(o[1])}, {"not": has(o[2])}]}),
    "T5": ("test", lambda o, S: {"and": [{"or": [has(o[0]), has(o[1])]}, {"or": [has(o[2]), has(o[3])]}]}),
    "T6": ("test", lambda o, S: {"and": [has(o[0]), {"not": {"and": [has(o[1]), has(o[2])]}}]}),
    "T7": ("test", lambda o, S: {"or": [{"and": [has(o[0]), {"not": has(o[1])}]}, {"and": [has(o[2]), has(o[3])]}]}),
    "T8": ("test", lambda o, S: {"and": [{"scene": S}, has(o[0]), {"not": has(o[1])}]} if S else None),
}
DIMG = IM["dev"]
def rate(phi, S): return sum(ev(phi, GOLD[i], S) for i in DIMG) / len(DIMG)
rng = random.Random("bool-v2-20261013"); SC = {}; seen = set()
def nonce():
    syl = ["mo", "ta", "ve", "ku", "ri", "sa", "lo", "ne", "pi", "zu"]
    while True:
        n = "".join(rng.choice(syl) for _ in range(3)) + rng.choice(["x", "q", "th"])
        if n not in SC and n not in U2 and n not in UW: return n
for t, (sp, b) in TEMPL.items():
    made = tries = 0
    while made < 8 and tries < 100000:
        tries += 1; o = rng.sample(POOL, 4)
        if len({frozenset(leaves(x)) for x in o}) < 4: continue
        S_ = rng.choice([k for k, v in SC.items() if v["template"] in ("T1", "T2")]) if t == "T8" and any(v["template"] in ("T1", "T2") for v in SC.values()) else None
        phi = b(o, S_)
        if phi is None: continue
        key = json.dumps(phi, sort_keys=True)
        if key in seen: continue
        r = rate(phi, SC)
        if not 0.10 <= r <= 0.60: continue
        seen.add(key); SC[nonce()] = {"family": t, "template": t, "split": sp, "formula": phi, "dev_positive_rate": round(r, 3)}; made += 1
# o2 definitions take precedence over WordNet ones for the 5 shared names (animal, food, furniture, sports equipment, vehicle), exactly as in
# leaves() used for the gold labels. Fix of 2026-10-13: the previous order let WordNet overwrite o2 (definition/gold mismatch), see HARNESS_CHANGELOG.
onto = {k: v for k, v in UW.items()}; onto.update({k: dict(v) for k, v in U2.items()}); onto.update({k: dict(v, scene=True) for k, v in SC.items()})
assert all(set(onto[k]["members"]) == leaves(k) for k in onto if "members" in onto[k])
json.dump(onto, open(f"{OUT}/user_ontology_boolv2.json", "w"), indent=1)
for sp in ("dev", "test"):
    out = []
    for i in IM[sp]:
        ys, ns = [], []
        for k, v in SC.items():
            if v["split"] != sp: continue
            (ys if ev(v["formula"], GOLD[i], SC) else ns).append(rec(i, sp, k, v["template"], ev(v["formula"], GOLD[i], SC)))
        r_ = random.Random(f"boolv2|{i}"); r_.shuffle(ys); r_.shuffle(ns); m = min(4, len(ys), len(ns)); out += ys[:m] + ns[:m]
    with open(f"{OUT}/{sp}_user_boolv2.jsonl", "w") as fh:
        for x in out: fh.write(json.dumps(x) + "\n")
    rep[f"boolv2_{sp}"] = {"questions": len(out), "concepts": sum(v["split"] == sp for v in SC.values()), "templates": sorted({v["template"] for v in SC.values() if v["split"] == sp})}
json.dump(rep, open(f"{OUT}/REPORT.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_concepts")}, indent=1)); print(rep["retail_2021_concepts"])
