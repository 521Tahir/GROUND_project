"""OntoControl compiler stress set (V1, added 2026-10-12 after the preliminary review; compile-only, no images).
Tests where symbolic and LLM compilation can differ beyond the benchmark: (D) deep chains, (E) removals of members inherited through nesting,
(I) invalid definitions (cycles, contradictory add/remove, attribute conditions outside the fragment), (V) members outside the vocabulary.
Expected output per concept comes from the reference compiler (GROUND_V1/code/v1_fragment_compiler.py semantics): D/E exact member list,
I -> INVALID, V -> PARTIAL (known members + UNKNOWN). Fixed RNG. Writes ontocontrol/user_ontology_stress.json (+ empty control file)."""
import json, os, random
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"]); rng = random.Random("stress-20261012")
SYL = ["vo", "ra", "ki", "lu", "me", "do", "fa", "zi", "pu", "te", "go", "ne"]; used = set()
def nm():
    while True:
        n = "".join(rng.choice(SYL) for _ in range(3))
        if n not in used: used.add(n); return n
T = {}
def put(n, fam, rules, expect): T[n] = {"family": fam, "rules": rules, "expect": expect}
def members(n):          # reference closure for valid concepts
    d = T[n]; L = set()
    for r in d["rules"]:
        if r["type"] == "union":
            for o in r["of"]: L |= members(o) if o in T else {o}
    for r in d["rules"]:
        if r["type"] == "remove": L -= set(r["of"])
        if r["type"] == "add": L |= set(r["of"])
    return L
for depth in (4, 6, 8, 10):                                   # D: chains; each level adds one leaf
    for _ in range(3):
        lv = rng.sample(COCO, depth + 2); prev = nm(); put(prev, "D-helper", [{"type": "union", "of": lv[:2]}], None)
        for j in range(1, depth):
            n = nm(); put(n, "D-helper", [{"type": "union", "of": [prev, lv[j + 1]]}], None); prev = n
        T[prev]["family"] = f"D{depth}"; T[prev]["expect"] = {"status": "ok", "members": sorted(members(prev))}
for _ in range(6):                                            # E: remove members inherited through a sub-concept, add foreign ones
    lv = rng.sample(COCO, 9); sub = nm(); put(sub, "E-helper", [{"type": "union", "of": lv[:4]}], None)
    q = nm(); put(q, "E", [{"type": "union", "of": [sub, lv[4], lv[5]]}, {"type": "remove", "of": [lv[1], lv[4]]}, {"type": "add", "of": [lv[6], lv[7]]}], None)
    T[q]["expect"] = {"status": "ok", "members": sorted(members(q))}
for k in range(3):                                            # I-cycle
    a, b = nm(), nm(); lv = rng.sample(COCO, 3)
    put(a, "I-cycle", [{"type": "union", "of": [b, lv[0]]}], {"status": "invalid"}); put(b, "I-cycle-helper", [{"type": "union", "of": [a, lv[1], lv[2]]}], None)
for k in range(3):                                            # I-contradiction
    lv = rng.sample(COCO, 5); q = nm(); put(q, "I-contradiction", [{"type": "union", "of": lv[:3]}, {"type": "remove", "of": [lv[3]]}, {"type": "add", "of": [lv[3]]}], {"status": "invalid"})
for k, (obj, attr) in enumerate((("car", "red"), ("dog", "sitting on a couch"), ("cup", "made of glass"))):   # I-attribute (outside fragment)
    q = nm(); put(q, "I-attribute", [{"type": "attribute", "of": [obj], "attr": attr}], {"status": "invalid"})
for k, oov in enumerate(("scooter", "wheelbarrow", "tricycle")):                                             # V: out-of-vocabulary member
    lv = rng.sample(COCO, 3); q = nm(); put(q, "V-oov", [{"type": "union", "of": lv + [oov]}], {"status": "partial", "members": sorted(lv)})
for n, d in T.items():
    d["members"] = sorted(members(n)) if (d["expect"] or {}).get("status") == "ok" or d["family"].endswith("helper") and not d["family"].startswith("I") else []
json.dump(T, open(f"{O}/user_ontology_stress.json", "w"), indent=1); json.dump({}, open(f"{O}/control_ontology_stress.json", "w"))
print({f: sum(d["family"] == f for d in T.values()) for f in sorted({d["family"] for d in T.values()})})
