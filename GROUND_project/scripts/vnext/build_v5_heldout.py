"""GROUND V5 confirmatory benchmarks on NEW fresh images (PartialMix-V5, Bool-V5). Same construction as build_v3_heldout.py (whose design
was frozen for V3), with new seeds, exclusion of every image used by V2, V3 and V4 or appearing in any artefact, and two additional held-out
Bool templates in which variables are shared across clauses with mixed polarity, the regime in which compositional (Kleene) evaluation is
not exact (Proposition 3 of the V3 report):
  T11 (a or not b) and (b or not c) and (c or not a)            (cyclic implication chain; every variable occurs in both polarities)
  T12 (a and not b) or (b and not c) or (c and not d) or (d and not a)
Nothing here reads any model output. The frozen protocol for V5 is GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md.
Writes ontocontrol/v5/*."""
import json, os, re, zipfile, hashlib, random, collections, glob
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"; OUT = O + "/v5"; os.makedirs(OUT, exist_ok=True)
D = "/ceph_data/tahirahmad/GROUND_v2/data"
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_val2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; COCO = sorted(cn.values()); GOLD = collections.defaultdict(set); fname = {}
for im in inst["images"]: fname[im["id"]] = im["file_name"]
for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
used = set(int(x) for x in open(f"{O}/v2/excluded_val2014_ids.txt").read().split())
for d_ in ("v2", "v3", "v4"):
    Jd = json.load(open(f"{O}/{d_}/images.json")); used |= set(Jd["dev"]) | set(Jd["test"])
for f in glob.glob(f"{O}/**/*.jsonl", recursive=True) + glob.glob(f"{W}/ontocontrol_lvis/**/*.jsonl", recursive=True):
    if "/v5/" in f: continue
    for l in open(f):
        try: used.add(int(json.loads(l)["image_id"]))
        except Exception: pass
cand = sorted(i for i in fname if i not in used and len(GOLD[i]) >= 2)
split = {i: ("test" if int(hashlib.sha1(f"v5heldout|{i}".encode()).hexdigest(), 16) % 3 else "dev") for i in cand}
rng = random.Random("v5-heldout-images-20261020"); IM = {}
for sp, n in (("dev", 200), ("test", 400)):
    pool = [i for i in cand if split[i] == sp]; rng.shuffle(pool); IM[sp] = sorted(pool[:n])
json.dump({"dev": IM["dev"], "test": IM["test"], "file": {str(i): fname[i] for i in IM["dev"] + IM["test"]}, "n_excluded_ids": len(used)}, open(f"{OUT}/images.json", "w"))
open(f"{OUT}/excluded_ids.txt", "w").write("\n".join(map(str, sorted(used))))
def rec(i, cat, fam, g, **kw): return dict({"image_id": i, "file": fname[i], "zip": "val2014", "category": cat, "family": fam, "gold": g}, **kw)
# ---------------- (1) PartialMix ----------------
R = json.load(open(f"{O}/v2/user_ontology_retail_2021.json"))
def leaves_retail(k, seen=()):
    out = set()
    for o in R[k]["rules"][0]["of"]:
        out |= leaves_retail(o, seen + (k,)) if o in R else {o}
    return out
OBJ = {}
for k in sorted(R):
    open_ = int(hashlib.sha1(f"v5declare|{k}".encode()).hexdigest(), 16) % 2 == 0
    mem = sorted(leaves_retail(k)); of = mem + ([f"other kinds of {k} not listed"] if open_ else [])
    OBJ[k] = {"family": "PM-OBJ", "declared": "open" if open_ else "closed", "rules": [{"type": "union", "of": of}], "members": mem, "status": "partial" if open_ else "ok"}
names = sorted(OBJ); prng = random.Random("partialmix-v5-20261020"); SC = {}; seen = set()
def has(x): return {"has": x}
TPL = {"P1": lambda a: {"and": [has(a[0]), {"not": has(a[1])}]}, "P2": lambda a: {"or": [has(a[0]), has(a[1])]}, "P3": lambda a: {"and": [has(a[0]), has(a[1])]},
       "P4": lambda a: {"not": has(a[0])}, "P5": lambda a: {"and": [has(a[0]), {"not": has(a[1])}, {"not": has(a[2])}]}}
for t, b in TPL.items():
    made = 0
    while made < 8:
        a = prng.sample(names, 3)
        if len({frozenset(OBJ[x]["members"]) for x in a}) < 3: continue
        phi = b(a); key = json.dumps(phi, sort_keys=True)
        if key in seen: continue
        seen.add(key); SC[f"PM-{t}-{made}"] = {"family": t, "formula": phi, "scene": True}; made += 1
PM = dict(OBJ); PM.update(SC)
def gold3(phi, P):
    """exact three-valued gold: observable leaves fixed by the labels, external operands free"""
    def ev(ph, ext):
        k = next(iter(ph))
        if k == "has":
            x = ph["has"]; d = PM[x]
            return bool(set(d["members"]) & P) or (d["declared"] == "open" and ext[x])
        if k == "not": return not ev(ph["not"], ext)
        if k == "and": return all(ev(y, ext) for y in ph["and"])
        return any(ev(y, ext) for y in ph["or"])
    opens = sorted({x for x in json.dumps(phi).split('"') if x in OBJ and OBJ[x]["declared"] == "open"})
    vals = set()
    for bits in range(1 << len(opens)):
        vals.add(ev(phi, {x: bool(bits >> j & 1) for j, x in enumerate(opens)}))
    return "YES" if vals == {True} else "NO" if vals == {False} else "UNKNOWN"
json.dump(PM, open(f"{OUT}/user_ontology_partialmix.json", "w"), indent=1)
rep = {"images": {k: len(v) for k, v in IM.items()}, "excluded_ids": len(used), "partialmix_declared": collections.Counter(v["declared"] for v in OBJ.values())}
for sp in ("dev", "test"):
    out = []
    for i in IM[sp]:
        by = collections.defaultdict(list)
        for k, v in PM.items():
            phi = v["formula"] if v.get("scene") else has(k); by[gold3(phi, GOLD[i])].append(k)
        r_ = random.Random(f"pm|{i}")
        for g_, ks in sorted(by.items()):
            r_.shuffle(ks)
            for k in ks[:2]: out.append(rec(i, k, PM[k]["family"], g_, gold3=g_, declared=PM[k].get("declared")))
    with open(f"{OUT}/{sp}_user_partialmix.jsonl", "w") as fh:
        for x in out: fh.write(json.dumps(x) + "\n")
    rep[f"partialmix_{sp}"] = {"questions": len(out), "gold": collections.Counter(x["gold3"] for x in out), "concepts": len({x["category"] for x in out})}
# ---------------- (2) Bool-V3 ----------------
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
TEMPL = {
    "T1": ("dev", 2, lambda o, S: {"and": [has(o[0]), has(o[1])]}),
    "T2": ("dev", 2, lambda o, S: {"and": [has(o[0]), {"not": has(o[1])}]}),
    "T3": ("dev", 3, lambda o, S: {"or": [{"and": [has(o[0]), has(o[1])]}, has(o[2])]}),
    "T4": ("test", 3, lambda o, S: {"and": [has(o[0]), {"not": has(o[1])}, {"not": has(o[2])}]}),
    "T5": ("test", 4, lambda o, S: {"and": [{"or": [has(o[0]), has(o[1])]}, {"or": [has(o[2]), has(o[3])]}]}),
    "T6": ("test", 3, lambda o, S: {"and": [has(o[0]), {"not": {"and": [has(o[1]), has(o[2])]}}]}),
    "T7": ("test", 4, lambda o, S: {"or": [{"and": [has(o[0]), {"not": has(o[1])}]}, {"and": [has(o[2]), has(o[3])]}]}),
    "T8": ("test", 2, lambda o, S: {"and": [{"scene": S}, has(o[0]), {"not": has(o[1])}]} if S else None),
    "T9": ("test", 8, lambda o, S: {"and": [{"or": [has(o[2 * j]), {"not": has(o[2 * j + 1])}]} for j in range(4)]}),
    "T10": ("test", 6, lambda o, S: {"or": [{"and": [has(o[2 * j]), {"not": has(o[2 * j + 1])}]} for j in range(3)]}),
    "T11": ("test", 3, lambda o, S: {"and": [{"or": [has(o[0]), {"not": has(o[1])}]}, {"or": [has(o[1]), {"not": has(o[2])}]}, {"or": [has(o[2]), {"not": has(o[0])}]}]}),
    "T12": ("test", 4, lambda o, S: {"or": [{"and": [has(o[j]), {"not": has(o[(j + 1) % 4])}]} for j in range(4)]}),
}
BV2 = {json.dumps(v["formula"], sort_keys=True) for d_ in ("v2/user_ontology_boolv2.json", "v3/user_ontology_boolv3.json") for v in json.load(open(f"{O}/{d_}")).values() if "formula" in v}
DIMG = IM["dev"]; brng = random.Random("bool-v5-20261020"); BSC = {}; bseen = set(BV2)
def rate(phi, S): return sum(ev(phi, GOLD[i], S) for i in DIMG) / len(DIMG)
def nonce():
    syl = ["da", "ke", "mi", "no", "pu", "ra", "si", "to", "vu", "ze"]
    while True:
        n = "".join(brng.choice(syl) for _ in range(3)) + brng.choice(["n", "k", "sh"])
        if n not in BSC and n not in U2 and n not in UW: return n
for t, (sp, k, b) in TEMPL.items():
    made = tries = 0
    while made < 8 and tries < 200000:
        tries += 1; o = brng.sample(POOL, k)
        if len({frozenset(leaves(x)) for x in o}) < k: continue
        S_ = brng.choice([kk for kk, v in BSC.items() if v["template"] in ("T1", "T2")]) if t == "T8" and any(v["template"] in ("T1", "T2") for v in BSC.values()) else None
        phi = b(o, S_)
        if phi is None: continue
        key = json.dumps(phi, sort_keys=True)
        if key in bseen: continue
        r = rate(phi, BSC)
        if not 0.10 <= r <= 0.60: continue
        bseen.add(key); BSC[nonce()] = {"family": t, "template": t, "split": sp, "formula": phi, "dev_positive_rate": round(r, 3)}; made += 1
onto = {k: v for k, v in UW.items()}; onto.update({k: dict(v) for k, v in U2.items()}); onto.update({k: dict(v, scene=True) for k, v in BSC.items()})
assert all(set(onto[k]["members"]) == leaves(k) for k in onto if "members" in onto[k])
json.dump(onto, open(f"{OUT}/user_ontology_boolv3.json", "w"), indent=1)
for sp in ("dev", "test"):
    out = []
    for i in IM[sp]:
        ys, ns = [], []
        for kk, v in BSC.items():
            if v["split"] != sp: continue
            g_ = ev(v["formula"], GOLD[i], BSC); (ys if g_ else ns).append(rec(i, kk, v["template"], g_))
        r_ = random.Random(f"boolv3|{i}"); r_.shuffle(ys); r_.shuffle(ns); m = min(4, len(ys), len(ns)); out += ys[:m] + ns[:m]
    with open(f"{OUT}/{sp}_user_boolv3.jsonl", "w") as fh:
        for x in out: fh.write(json.dumps(x) + "\n")
    rep[f"boolv3_{sp}"] = {"questions": len(out), "concepts": sum(v["split"] == sp for v in BSC.values()), "templates": sorted({v["template"] for v in BSC.values() if v["split"] == sp})}
json.dump(rep, open(f"{OUT}/REPORT.json", "w"), indent=1, default=dict); print(json.dumps(rep, indent=1, default=dict))
