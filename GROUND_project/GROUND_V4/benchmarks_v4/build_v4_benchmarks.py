"""GROUND-V4 benchmarks on NEW images (built and verified before any model output exists on them; hashes go into PREREGISTRATION.md).

Images: COCO images that have LVIS v1 val annotations AND Visual Genome attribute annotations, at least two COCO classes, and appear in NO
earlier artefact (every id in the V2/V3 exclusion lists, all ontocontrol/**.jsonl, ontocontrol_lvis/**.jsonl). Split by sha1("v4|id") into
DEV (300) and TEST (600) with a fixed seed.

Ontologies (all with a natural-language form and a formal form):
  GPT      Google Product Taxonomy 2021, mapped to COCO without any model (full-name match to COCO names / LVIS synonyms; 'person' excluded).
           A node is OPEN iff some product node in its subtree maps to no COCO class (the taxonomy's own unlisted kinds), CLOSED otherwise.
  SAFETY   26 workplace/home safety rules over 12 hazard categories (benchmarks_v4/policies.py), written for this study.
  INVENT   12 inventory/resale rules over 8 categories with exclusions and additions, written for this study.
Benchmarks:
  PartialMix-H   three-state questions on GPT template concepts (P1-P5), all SAFETY and INVENT rules, and object concepts; gold = exact
                 three-valued value from exhaustive COCO labels with external names free.
  PartialMix-LVIS three-state questions on the GPT taxonomy mapped to the 1,203 LVIS classes (open iff unmapped product nodes remain); leaf gold
                 from LVIS federated labels: positive = T, verified negative = F, otherwise U; gold = exact three-valued value.
  Bool-V4        new Boolean concepts (generator of Bool-V3 with a new seed and no repeated formula); DEV templates T1-T3, TEST T4-T10.
  Count-V4       cardinality templates over GPT/policy/COCO categories; counts from COCO instance annotations (a crowd annotation makes the
                 count interval [n, inf)); open categories add a free external count; three-state gold by exact integer reasoning.
  Attr-V4        colour-attribute templates; attribute gold from Visual Genome: T if some member instance carries the colour; F if no member
                 instance exists, or if every member instance (VG objects >= COCO instances) carries a colour and none carries this one; else U.
Names: every scene concept is assigned, by sha1("v4name|<concept>"), to a NONCE name, a NEUTRAL real name (its own descriptive name) or a
MISLEADING real name (the descriptive name of a different rule/concept of the same ontology); the condition is recorded per question.
Writes ontocontrol/v4/*."""
import json, os, re, zipfile, hashlib, random, collections, glob, sys
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from benchmarks_v4.policies import SAFETY_OBJECTS, SAFETY_RULES, INVENTORY_OBJECTS, INVENTORY_RULES, formal
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; OUT = O + "/v4"; os.makedirs(OUT, exist_ok=True)
D = "/ceph_data/tahirahmad/GROUND_v2/data"; G = D + "/gpt_taxonomy"
H = lambda s: int(hashlib.sha1(s.encode()).hexdigest(), 16)
# ---------------- COCO (train+val 2014) ----------------
cn = {}; GOLD = collections.defaultdict(set); CNT = collections.defaultdict(collections.Counter); CROWD = collections.defaultdict(set); fname = {}; zipof = {}
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z:
    for sp in ("val2014", "train2014"):
        inst = json.loads(z.read(f"annotations/instances_{sp}.json"))
        cn.update({c["id"]: c["name"] for c in inst["categories"]})
        for im in inst["images"]: fname[im["id"]] = im["file_name"]; zipof[im["id"]] = sp
        for a in inst["annotations"]:
            c = cn[a["category_id"]]; GOLD[a["image_id"]].add(c)
            if a.get("iscrowd"): CROWD[a["image_id"]].add(c)
            else: CNT[a["image_id"]][c] += 1
        del inst
COCO = sorted(set(cn.values()))
# ---------------- LVIS val ----------------
with zipfile.ZipFile(f"{D}/lvis/lvis_v1_val.json.zip") as z: L = json.loads(z.read("lvis_v1_val.json"))
lcat = {c["id"]: c["name"] for c in L["categories"]}; LV = sorted(lcat.values())
lsyn = {c["name"]: sorted({s.replace("_", " ").lower() for s in c["synonyms"]} | {c["name"].replace("_", " ").lower()}) for c in L["categories"]}
LPOS = collections.defaultdict(set); LNEG = {}; LNE = {}
for a in L["annotations"]: LPOS[a["image_id"]].add(lcat[a["category_id"]])
for im in L["images"]: LNEG[im["id"]] = {lcat[c] for c in im.get("neg_category_ids", [])}; LNE[im["id"]] = {lcat[c] for c in im.get("not_exhaustive_category_ids", [])}
del L
# ---------------- Visual Genome attributes on COCO images ----------------
vg = {x["image_id"]: x["coco_id"] for x in json.load(open(f"{D}/vg/image_data.json")) if x.get("coco_id")}
COLORS = ["red", "white", "black", "blue", "green", "yellow", "brown", "gray", "orange", "pink", "purple", "silver"]
c2l = json.load(open(W + "/ontocontrol_lvis/coco2lvis.json"))
coco_names = {}
for c in COCO:
    for s in {c} | set(lsyn.get(c2l.get(c, "").replace(" ", "_"), [])): coco_names.setdefault(s, set()).add(c)
def norm(s):
    s = s.lower().strip(); out = [s]
    if s.endswith("ies"): out.append(s[:-3] + "y")
    if s.endswith("es"): out.append(s[:-2])
    if s.endswith("s"): out.append(s[:-1])
    return out
VGO = collections.defaultdict(list)          # coco image id -> [(coco class, set(colours))]
for rec_ in json.load(open(f"{D}/vg/attributes.json")):
    cid = vg.get(rec_["image_id"])
    if not cid: continue
    for o in rec_.get("attributes", []):
        cls = set()
        for n in o.get("names", []):
            for v in norm(n):
                if v in coco_names and len(coco_names[v]) == 1: cls |= coco_names[v]
        if len(cls) != 1: continue
        cols = {("gray" if a.strip().lower() == "grey" else a.strip().lower()) for a in o.get("attributes", []) or []} & set(COLORS)
        VGO[cid].append((next(iter(cls)), cols))
# ---------------- exclusions and image selection ----------------
used = set(int(x) for x in open(f"{O}/v2/excluded_val2014_ids.txt").read().split())
for f in (f"{O}/v3/excluded_ids.txt",):
    used |= set(int(x) for x in open(f).read().split())
for j in (f"{O}/v2/images.json", f"{O}/v3/images.json"):
    J_ = json.load(open(j)); used |= set(J_["dev"]) | set(J_["test"])
for f in glob.glob(f"{O}/**/*.jsonl", recursive=True) + glob.glob(f"{W}/ontocontrol_lvis/**/*.jsonl", recursive=True):
    if "/v4/" in f: continue
    for l in open(f):
        try: used.add(int(json.loads(l)["image_id"]))
        except Exception: pass
cand = sorted(i for i in LPOS if i in fname and i in VGO and i not in used and len(GOLD[i]) >= 2)
split = {i: ("test" if H(f"v4|{i}") % 3 else "dev") for i in cand}; rng = random.Random("v4-images-20261014"); IM = {}
for sp, n in (("dev", 300), ("test", 600)):
    pool = [i for i in cand if split[i] == sp]; rng.shuffle(pool); IM[sp] = sorted(pool[:n])
ALL = IM["dev"] + IM["test"]
json.dump({"dev": IM["dev"], "test": IM["test"], "file": {str(i): fname[i] for i in ALL}, "zip": {str(i): zipof[i] for i in ALL},
           "n_candidates": len(cand), "n_excluded_ids": len(used)}, open(f"{OUT}/images.json", "w"))
def rec(i, bench, cat, fam, **kw): return dict({"image_id": i, "file": fname[i], "zip": zipof[i], "bench": bench, "category": cat, "family": fam}, **kw)
# ---------------- GPT taxonomy mapped to a vocabulary (COCO or LVIS) ----------------
def gpt_ontology(vocab_lookup, tag):
    T = {}
    for l in open(f"{G}/taxonomy-with-ids.en-US.current.txt"):
        if l.startswith("#") or not l.strip(): continue
        _, p = l.rstrip("\n").split(" - ", 1); T[p] = p.split(" > ")
    own = {}
    for k, p in T.items():
        hits = set()
        for n in norm(p[-1]):
            if n in vocab_lookup and len(vocab_lookup[n]) == 1: hits |= vocab_lookup[n]
        own[k] = sorted(hits)
    children = collections.defaultdict(set); desc = collections.defaultdict(set)
    for k, p in T.items():
        if len(p) > 1: children[" > ".join(p[:-1])].add(k)
        for d in range(1, len(p) + 1):
            if own[k]: desc[" > ".join(p[:d])] |= set(own[k])
    def leafnodes(k): return [k] if not children.get(k) else [x for c in children[k] for x in leafnodes(c)]
    cons = {k: s for k, s in desc.items() if len(s) >= 1 and len(T[k]) <= 5}
    nm = collections.Counter(T[k][-1] for k in cons); name = {k: T[k][-1] if nm[T[k][-1]] == 1 else f"{T[k][-1]} ({T[k][-2]})" for k in cons}
    onto = {}
    for k in cons:
        is_open = any(not own[x] for x in leafnodes(k))      # some product node of the subtree has no vocabulary class
        ops = sorted({name[c] for c in children.get(k, ()) if c in cons} | set(own[k]))
        of = ops + ([f"other kinds of {name[k]} not listed"] if is_open else [])
        onto[name[k]] = {"family": f"GPT-{tag}", "path": k, "rules": [{"type": "union", "of": of}], "members": sorted(cons[k]), "declared": "open" if is_open else "closed", "depth": len(T[k])}
    return onto
look_coco = collections.defaultdict(set)
for coco, l in c2l.items():
    if coco == "person": continue
    for s in set(lsyn.get(l.replace(" ", "_"), [])) | {coco}: look_coco[s].add(coco)
look_lvis = collections.defaultdict(set)
for l, syns in lsyn.items():
    if l in ("person", "baby", "boy", "girl", "man", "woman"): continue
    for s in syns: look_lvis[s].add(l)
GPT = gpt_ontology(look_coco, "COCO"); GPTL = gpt_ontology(look_lvis, "LVIS")
# keep a manageable, depth-limited object set: nodes with 1-12 members at depth 2-4
GPT = {k: v for k, v in GPT.items() if 1 <= len(v["members"]) <= 12 and 2 <= v["depth"] <= 4}
GPTL = {k: v for k, v in GPTL.items() if 2 <= len(v["members"]) <= 30 and 2 <= v["depth"] <= 4}
def fix_refs(onto):
    """drop union operands that refer to filtered-out concepts by replacing them with their members (keeps semantics)."""
    for k, v in onto.items():
        ops = []
        for o in v["rules"][0]["of"]:
            if o in onto or o.startswith("other kinds of") or o not in GPT_ALL[v["family"]]: ops.append(o)
            else:
                ops += GPT_ALL[v["family"]][o]["members"]
                if GPT_ALL[v["family"]][o]["declared"] == "open": v["declared"] = "open"
        if v["declared"] == "open" and not any(o.startswith("other kinds of") for o in ops): ops.append(f"other kinds of {k} not listed")
        v["rules"][0]["of"] = sorted(set(ops))
    return onto
GPT_ALL = {"GPT-COCO": gpt_ontology(look_coco, "COCO"), "GPT-LVIS": gpt_ontology(look_lvis, "LVIS")}
GPT = fix_refs(GPT); GPTL = fix_refs(GPTL)
SAF = formal(SAFETY_OBJECTS, SAFETY_RULES); INV = formal(INVENTORY_OBJECTS, INVENTORY_RULES)
# ---------------- exact gold evaluators (independent of the GROUND compiler) ----------------
def obj_leaves(onto, x, vocab):
    if x in vocab: return set(), set([x]) if False else ({x}, False)
def expand(onto, x, vocab, seen=()):
    """(leaf set, has_external) by direct recursion over the definitions."""
    if x in vocab: return {x}, False
    if x not in onto or x in seen: return set(), True
    d = onto[x]; L, E = set(), False
    for r in d["rules"]:
        if r["type"] == "union":
            for o in r["of"]:
                l, e = expand(onto, o, vocab, seen + (x,)); L |= l; E = E or e
    for r in d["rules"]:
        if r["type"] == "remove": L -= set(r["of"])
        if r["type"] == "add": L |= set(r["of"])
    return L, E
def expand_ext(onto, x, vocab, seen=()):
    """(leaf set, set of external-name variables) by direct recursion: an operand that is neither a vocabulary leaf nor a defined concept is an
    external name (e.g. "other kinds of X not listed"); a cycle is an external too. One variable per external name, shared across atoms."""
    if x in vocab: return {x}, set()
    if x in seen: return set(), {"cycle:" + x}
    if x not in onto: return set(), {x}
    d = onto[x]; L, E = set(), set()
    for r in d["rules"]:
        if r["type"] == "union":
            for o in r["of"]:
                l, e = expand_ext(onto, o, vocab, seen + (x,)); L |= l; E |= e
    for r in d["rules"]:
        if r["type"] == "remove": L -= set(r["of"])
        if r["type"] == "add": L |= set(r["of"])
    return L, E
def gold3(onto, phi, vocab, leaf_state, ext_state=None):
    """exact three-valued value: leaf_state(c) in {True, False, None}; external names free. Enumerates the free atoms of the formula."""
    atoms = []
    def collect(f):
        k = next(iter(f))
        if k == "has": atoms.append(f["has"])
        elif k == "not": collect(f["not"])
        elif k == "scene": collect(onto[f["scene"]]["formula"])
        else: [collect(y) for y in f[k]]
    collect(phi); atoms = sorted(set(atoms))
    # value of each has-atom: True if some member leaf True; False if all member leaves False and no external; else free (None)
    av = {}
    for a in atoms:
        Ls, E = expand(onto, a, vocab); st = [leaf_state(c) for c in Ls]
        av[a] = True if any(s is True for s in st) else (False if (not E and all(s is False for s in st)) else None)
    # atoms share leaves: free leaves/external names are the real variables. Enumerate assignments of the free LEAVES + one var per external.
    free_leaves = sorted({c for a in atoms for c in expand(onto, a, vocab)[0] if leaf_state(c) is None})
    EX = {a: expand_ext(onto, a, vocab)[1] for a in atoms}; ext_all = sorted(set().union(*EX.values())) if EX else []
    ext_fixed = {e: ext_state(e) for e in ext_all} if ext_state else {}
    ext_atoms = [e for e in ext_all if ext_fixed.get(e) is None]
    vals = set()
    import itertools
    if len(free_leaves) + len(ext_atoms) > 16: return None
    for bits in itertools.product((False, True), repeat=len(free_leaves) + len(ext_atoms)):
        fl = dict(zip(free_leaves, bits[:len(free_leaves)])); ea = dict(zip(ext_atoms, bits[len(free_leaves):]))
        def hv(a):
            Ls, E = expand(onto, a, vocab)
            return any((leaf_state(c) if leaf_state(c) is not None else fl[c]) for c in Ls) or any((ea[e] if e in ea else ext_fixed[e]) for e in EX[a])
        def ev(f):
            k = next(iter(f))
            if k == "has": return hv(f["has"])
            if k == "not": return not ev(f["not"])
            if k == "scene": return ev(onto[f["scene"]]["formula"])
            if k == "and": return all(ev(y) for y in f["and"])
            return any(ev(y) for y in f["or"])
        vals.add(ev(phi))
        if len(vals) == 2: return "UNKNOWN"
    return "YES" if vals == {True} else "NO"
# ---------------- names ----------------
SYL = ["da", "ke", "mi", "no", "pu", "ra", "si", "to", "vu", "ze", "lo", "fi"]
def nonce(seed, taken):
    r = random.Random(seed)
    while True:
        n = "".join(r.choice(SYL) for _ in range(3)) + r.choice(["n", "k", "sh", "x"])
        if n not in taken: taken.add(n); return n
def assign_names(scene, descriptive, pool_other, taken):
    """{scene concept: (display name, condition)}. Conditions by sha1("v4name|<concept>"): nonce / neutral (own descriptive name) /
    misleading (the descriptive name of a different concept of the same ontology whose own condition is not neutral). Display names are unique."""
    cond = {k: ("nonce", "neutral", "misleading")[H(f"v4name|{k}") % 3] for k in scene}
    out = {}
    for k in sorted(scene):
        if cond[k] == "neutral" and descriptive[k] not in taken: out[k] = (descriptive[k], "neutral"); taken.add(descriptive[k])
        elif cond[k] == "neutral": cond[k] = "nonce"
    free = [x for x in sorted(pool_other) if cond.get(x) != "neutral" and descriptive[x] not in taken]
    for k in sorted(scene):
        if cond[k] != "misleading": continue
        opts = [x for x in free if x != k and descriptive[x] not in taken]
        if opts: nm_ = descriptive[random.Random(f"v4mis|{k}").choice(opts)]; out[k] = (nm_, "misleading"); taken.add(nm_)
        else: cond[k] = "nonce"
    for k in sorted(scene):
        if k not in out: out[k] = (nonce(f"v4nonce|{k}", taken), "nonce")
    return out
REPORT = {"images": {k: len(v) for k, v in IM.items()}, "n_candidates": len(cand), "n_excluded_ids": len(used)}
# ---------------- PartialMix-H ----------------
def has(x): return {"has": x}
TPL = {"P1": lambda a: {"and": [has(a[0]), {"not": has(a[1])}]}, "P2": lambda a: {"or": [has(a[0]), has(a[1])]}, "P3": lambda a: {"and": [has(a[0]), has(a[1])]},
       "P4": lambda a: {"not": has(a[0])}, "P5": lambda a: {"and": [has(a[0]), {"not": has(a[1])}, {"not": has(a[2])}]}}
def gpt_templates(onto, seed, per=8):
    names = sorted(onto); r = random.Random(seed); SC = {}; seen = set()
    for t, b in TPL.items():
        made = tries = 0
        while made < per and tries < 100000:
            tries += 1; a = r.sample(names, 3)
            if len({frozenset(onto[x]["members"]) for x in a}) < 3 or any(set(onto[x]["members"]) & set(onto[y]["members"]) for x in a for y in a if x < y): continue
            phi = b(a); key = json.dumps(phi, sort_keys=True)
            if key in seen: continue
            seen.add(key)
            desc = {"P1": f"{a[0]} without {a[1]}", "P2": f"{a[0]} or {a[1]}", "P3": f"{a[0]} with {a[1]}", "P4": f"no {a[0]}", "P5": f"{a[0]} without {a[1]} or {a[2]}"}[t]
            SC[f"GPT-{t}-{made}"] = {"family": t, "formula": phi, "scene": True, "descriptive": desc}; made += 1
    return SC
def render_nl_gpt(onto, k):
    v = onto[k]; mem = [o for o in v["rules"][0]["of"] if not o.startswith("other kinds of")]
    return (f'In this task, the category "{k}" consists exactly of these product types: {", ".join(mem)}.' if v["declared"] == "closed"
            else f'In this task, the category "{k}" includes these product types: {", ".join(mem)}, and also other kinds of {k} that are not listed here.')
OBJS_H_PRE = sorted(GPT) + sorted(SAFETY_OBJECTS) + sorted(INVENTORY_OBJECTS)
PMH = {}; PMH.update({k: dict(v, nl=render_nl_gpt(GPT, k)) for k, v in GPT.items()}); PMH.update(SAF); PMH.update(INV)
GSC = gpt_templates(GPT, "v4-gpt-templates-20261014")
for k, v in GSC.items(): PMH[k] = v
taken = set(OBJS_H_PRE)
desc = {k: v["descriptive"] for k, v in GSC.items()}; desc.update({k: k for k in SAFETY_RULES}); desc.update({k: k for k in INVENTORY_RULES})
NAMES = {}
NAMES.update(assign_names(GSC, desc, GSC, taken)); NAMES.update(assign_names(SAFETY_RULES, desc, SAFETY_RULES, taken)); NAMES.update(assign_names(INVENTORY_RULES, desc, INVENTORY_RULES, taken))
SCENES_H = sorted(GSC) + sorted(SAFETY_RULES) + sorted(INVENTORY_RULES)
OBJS_H = sorted(GPT) + sorted(SAFETY_OBJECTS) + sorted(INVENTORY_OBJECTS)
def write(bench, items):
    for sp in ("dev", "test"):
        with open(f"{OUT}/{sp}_{bench}.jsonl", "w") as fh:
            for x in items[sp]: fh.write(json.dumps(x) + "\n")
def three_state_bench(bench, onto, scenes, objs, vocab, leaf_state_fn, per_state=2):
    items = {"dev": [], "test": []}
    for sp in ("dev", "test"):
        for i in IM[sp]:
            ls = leaf_state_fn(i); byst = collections.defaultdict(list)
            for k in scenes:
                g = gold3(onto, onto[k]["formula"], vocab, ls)
                if g: byst[g].append(rec(i, bench, k, onto[k]["family"], gold3=g, name=NAMES.get(k, (k, "neutral"))[0], name_cond=NAMES.get(k, (k, "neutral"))[1]))
            for k in objs:
                g = gold3(onto, has(k), vocab, ls)
                if g: byst[g].append(rec(i, bench, k, onto[k]["family"], gold3=g, name=k, name_cond="real", object_query=True))
            r_ = random.Random(f"{bench}|{i}")
            for st in ("YES", "NO", "UNKNOWN"):
                r_.shuffle(byst[st]); items[sp] += byst[st][:per_state]
    return items
coco_state = lambda i: (lambda c: c in GOLD[i])
# world-grounded state of external names (open GPT concepts): LVIS objects of the concept's taxonomy subtree beyond its COCO members
GPTL_byPath = {v["path"]: v for v in GPT_ALL["GPT-LVIS"].values()}
EXT_LVIS = {}
for k, v in GPT.items():
    if v["declared"] != "open": continue
    lv_members = set(GPTL_byPath.get(v["path"], {}).get("members", [])); coco_cp = {c2l.get(c, "").replace(" ", "_") for c in v["members"]}
    EXT_LVIS[k] = sorted(lv_members - coco_cp)
# a subtree is LVIS-closed iff every product node in it maps to some LVIS class (then "no unlisted kind present" is verifiable)
LVIS_CLOSED = {k: GPTL_byPath.get(GPT[k]["path"], {}).get("declared") == "closed" for k in EXT_LVIS}
EXT_RE = re.compile(r"^other kinds of (.+) not listed$")
def ext_world(i, strict=False):
    """world state of an external name "other kinds of X not listed" (only GPT concepts have a world grounding; policy categories stay free):
    TRUE if an LVIS-positive object is an unlisted kind of X; FALSE if every LVIS class that is an unlisted kind of X is verified absent
    (LVIS-vocabulary world: kinds outside LVIS's 1,203 classes are taken as absent) -- with strict=True only if, in addition, X's subtree is
    fully covered by LVIS classes; otherwise undetermined."""
    pos, neg = LPOS[i], LNEG[i]
    def st(e):
        m = EXT_RE.match(e); Ls = EXT_LVIS.get(m.group(1)) if m else None
        if Ls and set(Ls) & pos: return True
        if Ls and (LVIS_CLOSED.get(m.group(1)) or not strict) and set(Ls) <= neg: return False
        return None
    return st
PMH_items = three_state_bench("partialmix_h", PMH, SCENES_H, OBJS_H, set(COCO), coco_state)
# second gold: world-grounded (LVIS) value of external names; questions unchanged
for sp in PMH_items:
    for q in PMH_items[sp]:
        k = q["category"]; phi = PMH[k]["formula"] if "formula" in PMH[k] else has(k)
        q["gold3_world"] = gold3(PMH, phi, set(COCO), coco_state(q["image_id"]), ext_world(q["image_id"]))
        q["gold3_world_strict"] = gold3(PMH, phi, set(COCO), coco_state(q["image_id"]), ext_world(q["image_id"], strict=True))
REPORT["ext_lvis"] = {"open_gpt_concepts": len(EXT_LVIS), "with_lvis_extension": sum(bool(v) for v in EXT_LVIS.values())}
# ---------------- PartialMix-W: questions that are formally UNKNOWN because of an external name, stratified by WORLD gold ----------------
WCON = sorted(k for k in GPT if EXT_LVIS.get(k)); WSC = [k for k in GSC if any(x in WCON for x in re.findall(r'"has": "([^"]+)"', json.dumps(GSC[k]["formula"])))]
PMW = {"dev": [], "test": []}
for sp in ("dev", "test"):
    for i in IM[sp]:
        byst = collections.defaultdict(list); ls = coco_state(i); ew = ext_world(i)
        for k in WCON + WSC:
            phi = PMH[k]["formula"] if "formula" in PMH[k] else has(k)
            if gold3(PMH, phi, set(COCO), ls) != "UNKNOWN": continue
            gw = gold3(PMH, phi, set(COCO), ls, ew)
            if gw: byst[gw].append(rec(i, "partialmix_w", k, PMH[k]["family"], gold3="UNKNOWN", gold3_world=gw, gold3_world_strict=gold3(PMH, phi, set(COCO), ls, ext_world(i, True)), name=NAMES.get(k, (k, "real"))[0], name_cond=NAMES.get(k, (k, "real"))[1],
                                       object_query="formula" not in PMH[k]))
        r_ = random.Random(f"pmw|{i}")
        for st in ("YES", "NO", "UNKNOWN"): r_.shuffle(byst[st]); PMW[sp] += byst[st][:2]
write("partialmix_w", PMW)
REPORT["partialmix_w"] = {sp: dict(collections.Counter(x["gold3_world"] for x in PMW[sp]), n=len(PMW[sp])) for sp in PMW}
json.dump(EXT_LVIS, open(f"{OUT}/ext_lvis_partialmix_h.json", "w"), indent=1); json.dump(LVIS_CLOSED, open(f"{OUT}/ext_lvis_closed.json", "w"), indent=1); write("partialmix_h", PMH_items)
json.dump({"ontology": PMH, "names": NAMES}, open(f"{OUT}/ontology_partialmix_h.json", "w"), indent=1)
REPORT["partialmix_h"] = {sp: dict(collections.Counter(x["gold3"] for x in PMH_items[sp]), n=len(PMH_items[sp])) for sp in PMH_items}
REPORT["partialmix_h_world"] = {sp: dict(collections.Counter(x["gold3_world"] for x in PMH_items[sp])) for sp in PMH_items}
REPORT["formal_vs_world_changed"] = {sp: sum(x["gold3"] != x["gold3_world"] for x in PMH_items[sp]) for sp in PMH_items}
REPORT["gpt_coco"] = {"concepts": len(GPT), "open": sum(v["declared"] == "open" for v in GPT.values()), "closed": sum(v["declared"] == "closed" for v in GPT.values())}
# ---------------- PartialMix-LVIS ----------------
def lvis_state(i):
    pos, neg = LPOS[i], LNEG[i]
    return lambda c: True if c in pos else (False if c in neg else None)
LSC = gpt_templates(GPTL, "v4-gptl-templates-20261014")
PML = {k: dict(v, nl=render_nl_gpt(GPTL, k)) for k, v in GPTL.items()}; PML.update(LSC)
for k, v in LSC.items(): NAMES.setdefault(k, (nonce(f"v4nonce|L|{k}", taken), "nonce"))
PML_items = three_state_bench("partialmix_lvis", PML, sorted(LSC), sorted(GPTL), set(LV), lvis_state)
write("partialmix_lvis", PML_items); json.dump({"ontology": PML, "names": {k: NAMES[k] for k in LSC}}, open(f"{OUT}/ontology_partialmix_lvis.json", "w"), indent=1)
REPORT["partialmix_lvis"] = {sp: dict(collections.Counter(x["gold3"] for x in PML_items[sp]), n=len(PML_items[sp])) for sp in PML_items}
REPORT["gpt_lvis"] = {"concepts": len(GPTL), "open": sum(v["declared"] == "open" for v in GPTL.values())}
# ---------------- Bool-V4 ----------------
U2 = json.load(open(f"{O}/user_ontology_o2.json")); UW = json.load(open(f"{O}/user_ontology_wn.json"))
def bleaves(c): return set(U2[c]["members"]) if c in U2 else set(UW[c]["members"]) if c in UW else {c}
POOL = sorted(set(U2) | {k for k, v in UW.items() if v["family"] == "WN"} | set(COCO) - {"person"})
def bev(phi, P, S):
    k = next(iter(phi))
    if k == "has": return bool(bleaves(phi["has"]) & P)
    if k == "not": return not bev(phi["not"], P, S)
    if k == "and": return all(bev(x, P, S) for x in phi["and"])
    if k == "or": return any(bev(x, P, S) for x in phi["or"])
    if k == "scene": return bev(S[phi["scene"]]["formula"], P, S)
BT = {
    "T1": ("dev", 2, lambda o, S: {"and": [has(o[0]), has(o[1])]}), "T2": ("dev", 2, lambda o, S: {"and": [has(o[0]), {"not": has(o[1])}]}),
    "T3": ("dev", 3, lambda o, S: {"or": [{"and": [has(o[0]), has(o[1])]}, has(o[2])]}),
    "T4": ("test", 3, lambda o, S: {"and": [has(o[0]), {"not": has(o[1])}, {"not": has(o[2])}]}),
    "T5": ("test", 4, lambda o, S: {"and": [{"or": [has(o[0]), has(o[1])]}, {"or": [has(o[2]), has(o[3])]}]}),
    "T6": ("test", 3, lambda o, S: {"and": [has(o[0]), {"not": {"and": [has(o[1]), has(o[2])]}}]}),
    "T7": ("test", 4, lambda o, S: {"or": [{"and": [has(o[0]), {"not": has(o[1])}]}, {"and": [has(o[2]), has(o[3])]}]}),
    "T9": ("test", 8, lambda o, S: {"and": [{"or": [has(o[2 * j]), {"not": has(o[2 * j + 1])}]} for j in range(4)]}),
    "T10": ("test", 6, lambda o, S: {"or": [{"and": [has(o[2 * j]), {"not": has(o[2 * j + 1])}]} for j in range(3)]}),
}
seenF = {json.dumps(v["formula"], sort_keys=True) for f in (f"{O}/v2/user_ontology_boolv2.json", f"{O}/v3/user_ontology_boolv3.json") for v in json.load(open(f)).values() if "formula" in v}
brng = random.Random("bool-v4-20261014"); BSC = {}
def brate(phi): return sum(bev(phi, GOLD[i], BSC) for i in IM["dev"]) / len(IM["dev"])
for t, (sp, k, b) in BT.items():
    made = tries = 0
    while made < 8 and tries < 200000:
        tries += 1; o = brng.sample(POOL, k)
        if len({frozenset(bleaves(x)) for x in o}) < k: continue
        phi = b(o, None); key = json.dumps(phi, sort_keys=True)
        if key in seenF: continue
        r = brate(phi)
        if not 0.10 <= r <= 0.60: continue
        seenF.add(key); nm_ = f"BOOL-{t}-{made}"; BSC[nm_] = {"family": t, "template": t, "split": sp, "formula": phi, "scene": True, "dev_positive_rate": round(r, 3),
                                                              "descriptive": " and ".join(o[:2])}; made += 1
desc_b = {k: v["descriptive"] for k, v in BSC.items()}; NB = assign_names(BSC, desc_b, BSC, taken); NAMES.update(NB)
BOOL = {k: v for k, v in UW.items()}; BOOL.update({k: dict(v) for k, v in U2.items()}); BOOL.update(BSC)
items = {"dev": [], "test": []}
for sp in ("dev", "test"):
    for i in IM[sp]:
        ys, ns = [], []
        for kk, v in BSC.items():
            if v["split"] != sp: continue
            g_ = bev(v["formula"], GOLD[i], BSC); (ys if g_ else ns).append(rec(i, "bool_v4", kk, v["template"], gold=g_, name=NB[kk][0], name_cond=NB[kk][1]))
        r_ = random.Random(f"boolv4|{i}"); r_.shuffle(ys); r_.shuffle(ns); m = min(4, len(ys), len(ns)); items[sp] += ys[:m] + ns[:m]
write("bool_v4", items); json.dump({"ontology": BOOL, "names": NB}, open(f"{OUT}/ontology_bool_v4.json", "w"), indent=1)
REPORT["bool_v4"] = {sp: {"n": len(items[sp]), "concepts": sum(v["split"] == sp for v in BSC.values())} for sp in items}
# ---------------- Count-V4 ----------------
CNT_OBJ = {}
for k, v in list(SAF.items()) + list(INV.items()):
    if v["family"] == "POLICY-OBJ": CNT_OBJ[k] = v
for k in ("chair", "car", "person", "cup", "bottle", "book", "dog", "bowl"): pass
CT = {"C1": lambda a, k: {"count": a[0], "op": ">=", "k": k}, "C2": lambda a, k: {"count": a[0], "op": "<=", "k": k},
      "C3": lambda a, k: {"and": [{"count": a[0], "op": ">=", "k": k}, {"not": has(a[1])}]},
      "C4": lambda a, k: {"and": [{"count": a[0], "op": ">=", "k": 1}, {"count": a[1], "op": "<=", "k": k}]},
      "C5": lambda a, k: {"or": [{"count": a[0], "op": ">=", "k": k + 1}, has(a[1])]}}
crng = random.Random("count-v4-20261014"); CSC = {}; cobj = sorted(CNT_OBJ) + ["chair", "car", "person", "cup", "bottle", "book", "dog", "bowl"]
for t, b in CT.items():
    for j in range(8):
        a = crng.sample(cobj, 2); k = crng.choice([1, 2, 3]); CSC[f"COUNT-{t}-{j}"] = {"family": t, "formula": b(a, k), "scene": True, "descriptive": f"{a[0]} count {t}"}
def count_interval(onto, x, i, vocab):
    Ls, E = expand(onto, x, vocab)
    lo = sum(CNT[i][c] for c in Ls); crowd = any(c in CROWD[i] for c in Ls)
    return lo, (None if (crowd or E) else lo), Ls, E
def gold_count(onto, phi, i):
    """three-valued gold over integer completions: per atom the exact count interval; formulas combine atoms whose intervals are independent
    unless they share leaves -- here atoms are evaluated by enumerating completions of crowd/external increments 0..K (K = max k + 1)."""
    atoms = []
    def coll(f):
        k = next(iter(f))
        if k in ("has",): atoms.append(f["has"])
        elif k == "count": atoms.append(f["count"])
        elif k == "not": coll(f["not"])
        else: [coll(y) for y in f[k]]
    coll(phi); atoms = sorted(set(atoms)); vocab = set(COCO)
    info = {a: count_interval(onto, a, i, vocab) for a in atoms}
    # free increments: one per (atom with external) and one per crowd leaf; leaves shared between atoms share their crowd increment
    crowd_leaves = sorted({c for a in atoms for c in info[a][2] if c in CROWD[i]}); ext = [a for a in atoms if info[a][3]]
    import itertools
    vals = set()
    for bits in itertools.product(range(0, 5), repeat=len(crowd_leaves) + len(ext)):
        inc = dict(zip(crowd_leaves + [("E", a) for a in ext], bits))
        def cnt(a):
            lo, _, Ls, E = info[a]; n = lo + sum(inc[c] for c in Ls if c in CROWD[i]) + (inc[("E", a)] if E else 0)
            return n + (1 if any(c in CROWD[i] for c in Ls) else 0) * 0
        def ev(f):
            k = next(iter(f))
            if k == "has": return cnt(f["has"]) >= 1
            if k == "count": return cnt(f["count"]) >= f["k"] if f["op"] == ">=" else cnt(f["count"]) <= f["k"]
            if k == "not": return not ev(f["not"])
            if k == "and": return all(ev(y) for y in f["and"])
            return any(ev(y) for y in f["or"])
        vals.add(ev(phi))
        if len(vals) == 2: return "UNKNOWN"
    return "YES" if vals == {True} else "NO"
CNTO = dict(CNT_OBJ); CNTO.update(CSC); desc_c = {k: v["descriptive"] for k, v in CSC.items()}; NC = assign_names(CSC, desc_c, CSC, taken); NAMES.update(NC)
items = {"dev": [], "test": []}
for sp in ("dev", "test"):
    for i in IM[sp]:
        byst = collections.defaultdict(list)
        for kk, v in CSC.items():
            g = gold_count(CNTO, v["formula"], i); byst[g].append(rec(i, "count_v4", kk, v["family"], gold3=g, name=NC[kk][0], name_cond=NC[kk][1]))
        r_ = random.Random(f"countv4|{i}")
        for st in ("YES", "NO", "UNKNOWN"): r_.shuffle(byst[st]); items[sp] += byst[st][:2]
write("count_v4", items); json.dump({"ontology": CNTO, "names": NC}, open(f"{OUT}/ontology_count_v4.json", "w"), indent=1)
REPORT["count_v4"] = {sp: dict(collections.Counter(x["gold3"] for x in items[sp]), n=len(items[sp])) for sp in items}
# ---------------- Attr-V4 ----------------
AT_OBJ = {k: v for k, v in CNT_OBJ.items()}
ATT = {"A1": lambda a, c: {"has_attr": a[0], "attr": c}, "A2": lambda a, c: {"and": [{"has_attr": a[0], "attr": c}, {"not": has(a[1])}]},
       "A3": lambda a, c: {"or": [{"has_attr": a[0], "attr": c}, {"has_attr": a[1], "attr": c}]}, "A4": lambda a, c: {"and": [has(a[0]), {"not": {"has_attr": a[0], "attr": c}}]}}
arng = random.Random("attr-v4-20261014"); ASC = {}; aobj = sorted(AT_OBJ) + ["car", "bus", "truck", "chair", "couch", "umbrella", "cup", "bench"]
for t, b in ATT.items():
    for j in range(8):
        a = arng.sample(aobj, 2); col = arng.choice(["red", "white", "black", "blue", "green", "yellow"]); ASC[f"ATTR-{t}-{j}"] = {"family": t, "formula": b(a, col), "scene": True, "descriptive": f"{col} {a[0]}"}
def attr_state(onto, x, col, i):
    """True / False / None for 'some instance of x has colour col' from VG + COCO counts."""
    Ls, E = expand(onto, x, set(COCO))
    # COCO is authoritative for presence and counts: VG objects of a class with no COCO instance are ignored (dataset conflict)
    objs = [(c, cs) for c, cs in VGO[i] if c in Ls and (CNT[i][c] > 0 or c in CROWD[i])]
    if any(col in cs for _, cs in objs): return True
    ncoco = sum(CNT[i][c] for c in Ls); crowd = any(c in CROWD[i] for c in Ls)
    if E: return None
    if ncoco == 0 and not crowd: return False
    # per class: every COCO instance of every present member class must be covered by coloured VG objects lacking the colour
    for c in Ls:
        n_c = CNT[i][c]
        if c in CROWD[i]: return None
        if n_c == 0: continue
        oc = [cs for cc, cs in objs if cc == c]
        if not (len(oc) >= n_c and all(oc)): return None
    return False
def gold_attr(onto, phi, i):
    import itertools
    atoms = []
    def coll(f):
        k = next(iter(f))
        if k == "has": atoms.append(("has", f["has"], None))
        elif k == "has_attr": atoms.append(("attr", f["has_attr"], f["attr"]))
        elif k == "not": coll(f["not"])
        else: [coll(y) for y in f[k]]
    coll(phi); atoms = sorted(set(atoms))
    st = {}
    for kind, x, col in atoms:
        if kind == "has":
            Ls, E = expand(onto, x, set(COCO)); present = any(c in GOLD[i] for c in Ls); st[(kind, x, col)] = True if present else (None if E else False)
        else: st[(kind, x, col)] = attr_state(onto, x, col, i)
    # consistency: attr True implies has True (already true); free atoms enumerated with the constraint attr -> has
    free = [a for a in atoms if st[a] is None]; vals = set()
    for bits in itertools.product((False, True), repeat=len(free)):
        v = dict(st); v.update(dict(zip(free, bits)))
        if any(v[a] and not v.get(("has", a[1], None), True) for a in atoms if a[0] == "attr"): continue
        def ev(f):
            k = next(iter(f))
            if k == "has": return v[("has", f["has"], None)]
            if k == "has_attr": return v[("attr", f["has_attr"], f["attr"])]
            if k == "not": return not ev(f["not"])
            if k == "and": return all(ev(y) for y in f["and"])
            return any(ev(y) for y in f["or"])
        vals.add(ev(phi))
        if len(vals) == 2: return "UNKNOWN"
    return "YES" if vals == {True} else ("NO" if vals == {False} else None)
ATO = dict(AT_OBJ); ATO.update(ASC); desc_a = {k: v["descriptive"] for k, v in ASC.items()}; NA = assign_names(ASC, desc_a, ASC, taken); NAMES.update(NA)
items = {"dev": [], "test": []}
for sp in ("dev", "test"):
    for i in IM[sp]:
        byst = collections.defaultdict(list)
        for kk, v in ASC.items():
            g = gold_attr(ATO, v["formula"], i)
            if g: byst[g].append(rec(i, "attr_v4", kk, v["family"], gold3=g, name=NA[kk][0], name_cond=NA[kk][1]))
        r_ = random.Random(f"attrv4|{i}")
        for st_ in ("YES", "NO", "UNKNOWN"): r_.shuffle(byst[st_]); items[sp] += byst[st_][:2]
write("attr_v4", items); json.dump({"ontology": ATO, "names": NA}, open(f"{OUT}/ontology_attr_v4.json", "w"), indent=1)
REPORT["attr_v4"] = {sp: dict(collections.Counter(x["gold3"] for x in items[sp]), n=len(items[sp])) for sp in items}
json.dump({"COCO": COCO, "LVIS": LV, "COLORS": COLORS}, open(f"{OUT}/vocab.json", "w"))
json.dump({"counts": {str(i): dict(CNT[i]) for i in ALL}, "crowd": {str(i): sorted(CROWD[i]) for i in ALL}, "coco_labels": {str(i): sorted(GOLD[i]) for i in ALL},
           "lvis_pos": {str(i): sorted(LPOS[i]) for i in ALL}, "lvis_neg": {str(i): sorted(LNEG[i]) for i in ALL},
           "vg_colours": {str(i): [[c, sorted(cs)] for c, cs in VGO[i]] for i in ALL}}, open(f"{OUT}/labels.json", "w"))
json.dump(REPORT, open(f"{OUT}/REPORT.json", "w"), indent=1); print(json.dumps(REPORT, indent=1))
