"""Retail-OI (GROUND V2, M5/M9/confirmatory; design frozen 2026-10-13 before any model is run on it).
External, independently authored ontology: the Google Product Taxonomy, official versions 2015-02-19, 2019-07-10 and 2021-09-21
(downloaded unmodified; current file from google.com, older versions from web.archive.org snapshots). Images and gold: Open Images V7
VALIDATION images (a different image source from COCO) with HUMAN-VERIFIED image-level labels (Confidence 1 = verified present,
0 = verified absent).
Groundable leaves V: Open Images boxable classes that are LEAVES of the Open Images class hierarchy (so leaves are disjoint object types).
Mapping (deterministic, no LLM, no manual edits): a taxonomy node maps to a leaf class iff one '&'/','-separated part of its own name equals the
class display name after lower-casing and a fixed singularisation (ies->y, es->'', s->''); classes whose display name is ambiguous are skipped.
Ontology per version: every taxonomy node with >= 2 mapped leaves among its descendants becomes a user concept defined as the union of its
children (child taxonomy nodes that have mapped descendants, and its own mapped leaf if any) -- i.e. the taxonomy's own structure and names.
A concept whose subtree also contains products that map to no leaf is PARTIAL (its extension is not covered by V); this is recorded per concept.
Questions: images are split once into DEV / TEST by a hash of the image id (TEST is the frozen confirmatory set). For an image and a concept,
gold = yes if some member leaf is verified present; gold = no if EVERY member leaf is verified absent; otherwise the question is not
determinable and is not asked as a closed question. Per image up to 4 yes + 4 no closed questions per version (fixed RNG); plus, for PARTIAL
concepts, 'open' questions whose correct output is UNKNOWN unless a verified-present member gives a witness (reported separately).
Writes ontocontrol/retail/{user_ontology_retail_<v>.json, dev|test_user_retail_<v>.jsonl, leaves_needed.json, images.json, REPORT.json}."""
import csv, json, os, re, random, hashlib, collections
G = "/ceph_data/tahirahmad/GROUND_v2/data/gpt_taxonomy"; OI = "/ceph_data/tahirahmad/GROUND_v2/data/openimages"
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); OUT = W + "/ontocontrol/retail"; os.makedirs(OUT, exist_ok=True)
VERS = {"2015": "snap_20150611104220.txt", "2019": "snap_20190810151107.txt", "2021": "taxonomy-with-ids.en-US.current.txt"}
N_IMG = {"dev": 300, "test": 400}
def load_gpt(p):
    T = {}
    for l in open(p):
        if l.startswith("#") or not l.strip(): continue
        i, path = l.rstrip("\n").split(" - ", 1); T[int(i)] = path.split(" > ")
    return T
box = {r[0]: r[1] for r in csv.reader(open(f"{OI}/class-descriptions-boxable.csv"))}
H = json.load(open(f"{OI}/bbox_labels_600_hierarchy.json")); oi_leaf = set()
def walk(n):
    ch = n.get("Subcategory", [])
    if not ch and n["LabelName"] in box: oi_leaf.add(n["LabelName"])
    for c in ch: walk(c)
walk(H)
bylow = collections.defaultdict(list)
for m in oi_leaf: bylow[box[m].lower()].append(m)
uniq = {k: v[0] for k, v in bylow.items() if len(v) == 1}
def norms(s):
    s = s.lower().strip(); out = {s}
    if s.endswith("ies"): out.add(s[:-3] + "y")
    if s.endswith("es"): out.add(s[:-2])
    if s.endswith("s"): out.add(s[:-1])
    return out
def node_leaf(name):
    parts = [p.strip() for p in re.split(r"\s*&\s*|,\s*", name) if p.strip()]
    return sorted({box[uniq[n]].lower() for p in parts for n in norms(p) if n in uniq})
ver = {}
for v, f in VERS.items():
    T = load_gpt(f"{G}/{f}"); paths = {" > ".join(p): p for p in T.values()}
    children = collections.defaultdict(set); own = {}; desc_leaves = collections.defaultdict(set); unm = collections.Counter()
    for key, p in paths.items():
        own[key] = node_leaf(p[-1])
        if len(p) > 1: children[" > ".join(p[:-1])].add(key)
    for key, p in paths.items():
        for d in range(1, len(p) + 1):
            anc = " > ".join(p[:d])
            if own[key]: desc_leaves[anc] |= set(own[key])
            elif d == len(p) and not any(c for c in children.get(key, ())): unm[" > ".join(p[:d])] += 1
    # a node is 'covered' iff every product leaf node in its subtree maps to a leaf class
    def leaf_nodes(k): return [k] if not children.get(k) else [x for c in children[k] for x in leaf_nodes(c)]
    cons = {k: v_ for k, v_ in desc_leaves.items() if len(v_) >= 2}
    short = {}
    for k in cons:
        nm = paths[k][-1]; short.setdefault(nm, []).append(k)
    name = {k: (paths[k][-1] if len(short[paths[k][-1]]) == 1 else f"{paths[k][-1]} (in {paths[k][-2]})") for k in cons}
    onto = {}
    for k in cons:
        ops = sorted({name[c] for c in children.get(k, ()) if c in cons} | {l for c in children.get(k, ()) if c not in cons for l in desc_leaves.get(c, set())} | set(own[k]))
        uncovered = [x for x in leaf_nodes(k) if not own[x]]
        onto[name[k]] = {"family": "RETAIL", "path": k, "rules": [{"type": "union", "of": ops}], "members": sorted(cons[k]),
                         "status": "partial" if uncovered else "ok", "n_unmapped_product_types": len(uncovered), "depth": len(paths[k])}
    ver[v] = onto
leaves = sorted({l for o in ver.values() for c in o.values() for l in c["members"]}); name2mid = {box[m].lower(): m for m in oi_leaf}
# verified labels and image split
lab = collections.defaultdict(dict)
for r in csv.DictReader(open(f"{OI}/oidv7-val-annotations-human-imagelabels.csv")):
    lab[r["ImageID"]][r["LabelName"]] = r["Confidence"] == "1"
mids = {name2mid[l] for l in leaves}
cand = sorted(i for i, d in lab.items() if sum(1 for m in d if m in mids) >= 3)
split = {i: ("test" if int(hashlib.sha1(("retail|" + i).encode()).hexdigest(), 16) % 7 < 4 else "dev") for i in cand}
rng = random.Random("retail-images-20261013"); chosen = {}
for sp in ("dev", "test"):
    pool = [i for i in cand if split[i] == sp]; rng.shuffle(pool); chosen[sp] = sorted(pool[:N_IMG[sp]])
need = collections.defaultdict(set); rep = {"versions": {v: {"concepts": len(o), "partial": sum(c["status"] == "partial" for c in o.values()),
                                                            "max_depth": max(c["depth"] for c in o.values())} for v, o in ver.items()},
                                           "leaves": len(leaves), "candidate_images": len(cand)}
for v, onto in ver.items():
    for sp in ("dev", "test"):
        out, opn = [], []
        for iid in chosen[sp]:
            d = lab[iid]; ys, ns = [], []
            for k, c in onto.items():
                st = [d.get(name2mid[l]) for l in c["members"]]
                g = True if any(s is True for s in st) else (False if all(s is False for s in st) else None)
                rec = {"image_id": iid, "path": f"/ceph_data/tahirahmad/GROUND_v2/data/openimages/val_images/{iid}.jpg", "category": k, "family": "RETAIL",
                       "gold": g, "conflict": False, "depth": c["depth"], "concept_status": c["status"]}
                if c["status"] == "partial" and g is not True: opn.append(dict(rec, gold=None, expected="unknown"))
                elif g is True: ys.append(rec)
                elif g is False: ns.append(rec)
            r_ = random.Random(f"retail|{v}|{iid}"); r_.shuffle(ys); r_.shuffle(ns); m = min(4, len(ys), len(ns)); sel = ys[:m] + ns[:m]; out += sel
            for q in sel: need[iid] |= set(onto[q["category"]]["members"])
        with open(f"{OUT}/{sp}_user_retail_{v}.jsonl", "w") as f:
            for x in out: f.write(json.dumps(x) + "\n")
        r2 = random.Random(f"retail-open|{v}|{sp}"); r2.shuffle(opn); opn = opn[:600]
        with open(f"{OUT}/{sp}_open_retail_{v}.jsonl", "w") as f:
            for x in opn: f.write(json.dumps(x) + "\n")
        for q in opn: need[q["image_id"]] |= set(onto[q["category"]]["members"])
        rep.setdefault("questions", {})[f"{sp}_{v}"] = {"closed": len(out), "yes": sum(q["gold"] for q in out), "open_partial": len(opn), "images": len({q["image_id"] for q in out})}
    json.dump(onto, open(f"{OUT}/user_ontology_retail_{v}.json", "w"), indent=1)
json.dump({i: sorted(s) for i, s in need.items()}, open(f"{OUT}/leaves_needed.json", "w"))
json.dump({"dev": chosen["dev"], "test": chosen["test"], "leaf_mid": {l: name2mid[l] for l in leaves}}, open(f"{OUT}/images.json", "w"), indent=1)
rep["leaf_queries_total"] = sum(len(s) for s in need.values())
json.dump(rep, open(f"{OUT}/REPORT.json", "w"), indent=1); print(json.dumps(rep, indent=1))
