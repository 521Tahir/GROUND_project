"""V2 edit streams (candidate contribution C; design frozen 2026-10-13). For each base ontology (o1, o2, WordNet, Retail-2021) a seeded stream
of 30 edits, each applied to the previous version. Edit types (uniform, rejected/no-op draws are re-drawn):
  add_member      add(Q, {c}) for a leaf c not in L(Q)
  remove_member   remove(Q, {c}) for a leaf c in L(Q) (not producing an empty concept)
  reparent        replace one union operand of Q (a sub-concept or leaf) by another existing concept/leaf (no cycle)
  new_concept     a new concept defined as the union of two existing concepts/leaves; then referenced by an existing concept
  rename          rename a user concept everywhere (semantics-preserving)
  delete_concept  delete a concept that others reference -> they become PARTIAL (missing operand)
  new_leaf        add to Q a COCO leaf that no concept of the CURRENT version uses (forces new visual evidence for that leaf)
Each version is stored in the OntoControl rule format (union/add/remove) so that rule-text compilers can read it.
Writes ontocontrol/v2/edits/<base>/v<k>.json (k = 0..30) and stream.json (edit log)."""
import json, os, random, copy, zipfile
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
with zipfile.ZipFile("/ceph_data/tahirahmad/GROUND_v2/data/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
BASES = {"o1": f"{O}/user_ontology.json", "o2": f"{O}/user_ontology_o2.json", "WordNet": f"{O}/user_ontology_wn.json", "Retail": f"{O}/v2/user_ontology_retail_2021.json"}
def members(T, q, st=()):
    if q in COCO: return {q}
    if q not in T or q in st: return set()
    d = T[q]; rem = {x for r in d["rules"] if r["type"] == "remove" for x in r["of"]}; add = {x for r in d["rules"] if r["type"] == "add" for x in r["of"]}
    L = set().union(*[members(T, o, st + (q,)) for r in d["rules"] if r["type"] == "union" for o in r["of"]] or [set()])
    return (L - rem) | add
def reaches(T, a, b, st=()):
    if a == b: return True
    if a not in T or a in st: return False
    return any(reaches(T, o, b, st + (a,)) for r in T[a]["rules"] if r["type"] == "union" for o in r["of"])
for base, p in BASES.items():
    U = json.load(open(p)); T = {k: {"family": v.get("family", "X"), "rules": [{"type": r["type"], "of": list(r["of"])} for r in v["rules"] if r["type"] in ("union", "add", "remove")]} for k, v in U.items()}
    rng = random.Random(f"edits|{base}"); d_ = f"{O}/v2/edits/{base}"; os.makedirs(d_, exist_ok=True); log = []; nid = 0
    def save(k): json.dump({q: dict(v, members=sorted(members(T, q))) for q, v in T.items()}, open(f"{d_}/v{k}.json", "w"), indent=1)
    save(0)
    while len(log) < 30:
        kind = rng.choice(["add_member", "remove_member", "reparent", "new_concept", "rename", "delete_concept", "new_leaf"]); q = rng.choice(sorted(T)); T0 = copy.deepcopy(T)
        try:
            if kind == "add_member":
                c = rng.choice([x for x in COCO if x not in members(T, q)]); rem = [r for r in T[q]["rules"] if r["type"] == "remove" and c in r["of"]]
                for r in rem: r["of"].remove(c)
                T[q]["rules"].append({"type": "add", "of": [c]}); info = c
            elif kind == "remove_member":
                L = members(T, q)
                if len(L) < 3: raise ValueError
                c = rng.choice(sorted(L)); [r["of"].remove(c) for r in T[q]["rules"] if r["type"] == "add" and c in r["of"]]
                if c in members(T, q): T[q]["rules"].append({"type": "remove", "of": [c]})
                info = c
            elif kind == "reparent":
                r = [r for r in T[q]["rules"] if r["type"] == "union"][0]; i = rng.randrange(len(r["of"])); new = rng.choice(sorted(set(T) | set(COCO)) )
                if new == q or reaches(T, new, q) or new in r["of"]: raise ValueError
                info = (r["of"][i], new); r["of"][i] = new
            elif kind == "new_concept":
                nid += 1; n = f"{base.lower()}_new{nid}"; ops = rng.sample(sorted(set(T) | set(COCO)), 2)
                T[n] = {"family": "NEW", "rules": [{"type": "union", "of": ops}]}
                if reaches(T, n, q): raise ValueError
                [r for r in T[q]["rules"] if r["type"] == "union"][0]["of"].append(n); info = (n, ops)
            elif kind == "rename":
                nid += 1; n = f"{q} v{nid}" if T[q]["family"] in ("RETAIL", "WN", "WNedit", "F4") else f"renamed{nid}"
                T[n] = T.pop(q)
                for v in T.values():
                    for r in v["rules"]: r["of"] = [n if o == q else o for o in r["of"]]
                info = (q, n)
            elif kind == "delete_concept":
                users = [k for k, v in T.items() if any(q in r["of"] for r in v["rules"] if r["type"] == "union")]
                if not users: raise ValueError
                del T[q]; info = (q, users)
            elif kind == "new_leaf":
                used = set().union(*[members(T, k) for k in T]); free = [c for c in COCO if c not in used and c != "person"]
                if not free: raise ValueError
                c = rng.choice(free); T[q]["rules"].append({"type": "add", "of": [c]}); info = c
            if any(not members(T, k) and all(o in T or o in COCO for r in v["rules"] for o in r["of"]) for k, v in T.items()): raise ValueError
        except (ValueError, IndexError):
            T = T0; continue
        log.append({"k": len(log) + 1, "type": kind, "concept": q, "info": info}); save(len(log))
    json.dump(log, open(f"{d_}/stream.json", "w"), indent=1)
    print(base, {t: sum(e["type"] == t for e in log) for t in sorted({e["type"] for e in log})})
