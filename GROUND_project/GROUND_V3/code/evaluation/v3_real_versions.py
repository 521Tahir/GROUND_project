"""V3 Phase 6.2: REAL ontology changes. Eleven official Google Product Taxonomy versions (2011-03 ... 2021-09-21, Web Archive snapshots of the
official file, unmodified; ceph .../gpt_taxonomy/versions/ and the V2 downloads) are mapped to COCO with EXACTLY the V2 Retail rule (full name,
lower-cased and singularised, equal to a COCO name or one of its LVIS synonyms; 'person' excluded; ambiguous names skipped; no model). For each
version we build the groundable ontology (taxonomy nodes with >= 2 mapped descendants, defined as the union of their children) and diff
consecutive versions: concepts added/removed/renamed (by taxonomy path), membership changes, and the reverse-dependency closure.
Then, for every pair of consecutive versions with groundable changes, on the V2 fresh TEST images (A4-plain evidence, V2 Retail band;
post-review data):
  * incremental recompilation (Compiler.apply on the changed definitions) equals full recompilation;
  * answers that change between versions (per concept present in both);
  * evidence reuse: leaves needed by the new version that no earlier version needed;
  * stale-certificate detection: every certificate issued under version k for a changed concept must fail verification against version k+1,
    and every certificate for an unchanged concept must still verify.
Writes GROUND_V3/results/TABLE_DATA/v3_real_versions.json."""
import json, os, sys, re, glob, zipfile, collections, time
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide
from ground_onto.certificate import make_certificate, verify, closure_hash
from ground_onto.semantics import T, F, U
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; D = "/ceph_data/tahirahmad/GROUND_v2/data"; GV = D + "/gpt_taxonomy/versions"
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
def parse(path):
    T_ = {}; ver = None
    for l in open(path, errors="ignore"):
        l = l.rstrip("\n")
        if l.startswith("#"):
            m = re.search(r"Version:\s*(\S+)", l); ver = m.group(1) if m else ver; continue
        if not l.strip(): continue
        p = l.split(" - ", 1)[1] if re.match(r"^\d+ - ", l) else l
        T_[p] = p.split(" > ")
    return ver, T_
def groundable(T_):
    own = {}
    for k, p in T_.items():
        hits = set()
        for n in norms(p[-1]):
            if n in look and len(look[n]) == 1: hits |= look[n]
        own[k] = sorted(hits)
    children = collections.defaultdict(set); desc = collections.defaultdict(set)
    for k, p in T_.items():
        if len(p) > 1: children[" > ".join(p[:-1])].add(k)
        for d in range(1, len(p) + 1):
            if own[k]: desc[" > ".join(p[:d])] |= set(own[k])
    cons = {k: s for k, s in desc.items() if len(s) >= 2}
    onto = {}
    for k in cons:   # concepts keyed by taxonomy PATH (stable identity across versions); union of child concepts / groundable leaves
        ops = sorted({c for c in children.get(k, ()) if c in cons} | {l for c in children.get(k, ()) if c not in cons for l in desc.get(c, set())} | set(own[k]))
        onto[k] = {"rules": [{"type": "union", "of": ops}]}
    return onto, {k: sorted(v) for k, v in cons.items()}
files = sorted(glob.glob(GV + "/tax_*.txt")) + [D + "/gpt_taxonomy/taxonomy-with-ids.en-US.current.txt"]
VERS = []; seen_v = set()
for f in files:
    head = open(f, "rb").read(2)
    if head == b"\x1f\x8b": continue                       # compressed snapshot, skipped
    ver, T_ = parse(f)
    if len(T_) < 1000: continue                           # not a taxonomy file (e.g. an archived compressed/HTML response)
    ver = ver or "unversioned-" + re.search(r"tax_(\d{8})", f).group(1)
    if ver in seen_v: continue
    seen_v.add(ver); onto, mem = groundable(T_); VERS.append({"version": ver, "file": os.path.basename(f), "n_nodes": len(T_), "onto": onto, "members": mem})
_hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(_hs[:_hs.index("# ---------------- generic evaluation of one benchmark")], H)
LEAVES = H["LEAVES"]; band = json.load(open(V2 + "/results/TABLE_DATA/heldout.json"))["Retail-CLOSED"]["v2_rule"]; lo, hi = band["lo"], band["hi"]
test_imgs = [i for i in H["J"]["test"] if i in H["READY"]]
DEC = {i: {c: (T if H["p"](i, c) > hi else F if H["p"](i, c) <= lo else U) for c in LEAVES} for i in test_imgs}
SC = {i: {c: H["p"](i, c) for c in LEAVES} for i in test_imgs}
OUT = {"versions": [{"version": v["version"], "file": v["file"], "taxonomy_nodes": v["n_nodes"], "groundable_concepts": len(v["onto"]),
                     "groundable_classes": len(set().union(*v["members"].values())) if v["members"] else 0} for v in VERS], "transitions": []}
used = set()
for v in VERS[:1]:
    for m in v["members"].values(): used |= set(m)
for a, b in zip(VERS, VERS[1:]):
    A, B = a["onto"], b["onto"]
    added = sorted(set(B) - set(A)); removed = sorted(set(A) - set(B)); changed = sorted(k for k in set(A) & set(B) if A[k] != B[k])
    memchg = sorted(k for k in set(A) & set(B) if a["members"][k] != b["members"][k])
    tr = {"from": a["version"], "to": b["version"], "concepts_added": len(added), "concepts_removed": len(removed), "definitions_changed": len(changed),
          "membership_changed": len(memchg), "examples_added": added[:5], "examples_removed": removed[:5], "examples_membership_changed": memchg[:5]}
    if added or removed or changed:
        C = Compiler(json.loads(json.dumps(A)), LEAVES); t0 = time.perf_counter(); aff_total = 0
        for k in removed: _, aff = C.apply({"op": "delete", "concept": k}); aff_total += len(aff)
        for k in added + changed: _, aff = C.apply({"op": "set", "concept": k, "definition": B[k]}); aff_total += len(aff)
        t_inc = 1000 * (time.perf_counter() - t0); t0 = time.perf_counter(); Cf = Compiler(json.loads(json.dumps(B)), LEAVES); t_full = 1000 * (time.perf_counter() - t0)
        Ca = Compiler(json.loads(json.dumps(A)), LEAVES)
        both = sorted(set(A) & set(B)); n_ans = n_chg = 0; stale_ok = stale_n = keep_ok = keep_n = 0
        for i in test_imgs:
            for k in both:
                x, y = decide(Ca, k, DEC[i])[0], decide(Cf, k, DEC[i])[0]; n_ans += 1; n_chg += (x != y)
            for k in both[:]:
                cert = make_certificate(Ca, k, DEC[i], scores=SC[i], band=(lo, hi))
                okB = verify(cert, B, LEAVES, DEC[i], scores=SC[i], band=(lo, hi))
                if closure_hash(A, k) != closure_hash(B, k): stale_n += 1; stale_ok += (not okB)     # a definition in k's dependency closure changed
                else: keep_n += 1; keep_ok += okB
        new_leaves = set().union(*b["members"].values()) - used if b["members"] else set(); used |= new_leaves
        tr.update({"incremental_equals_full": C.R == Cf.R, "affected_concepts": aff_total, "t_incremental_ms": t_inc, "t_full_ms": t_full,
                   "answers_compared": n_ans, "answers_changed": n_chg, "new_leaf_queries_per_image": len(new_leaves), "new_leaves": sorted(new_leaves),
                   "stale_certificates_detected": f"{stale_ok}/{stale_n}", "unchanged_certificates_still_valid": f"{keep_ok}/{keep_n}"})
    OUT["transitions"].append(tr); print(json.dumps({k: v for k, v in tr.items() if not k.startswith("examples")}), flush=True)
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_real_versions.json", "w"), indent=1)
