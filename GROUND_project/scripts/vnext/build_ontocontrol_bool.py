"""OntoControl-Bool (V1 W2/W6 fragment extension; design pre-registered 2026-10-12 before any model was run on it).
Scene-level Boolean concepts over the o1 user ontology. An image-level concept S is defined by a formula
    phi ::= has(C) | not phi | and(phi, ...) | or(phi, ...) | scene(S')
where C is an o1 user concept or a COCO leaf and has(C) means "the image contains some instance of C" (C compiled to its o1 leaves).
Gold under exhaustive COCO labels: has(C) = 1[L(C) ∩ present(I) ≠ ∅], Boolean connectives as usual.
Families (target 10 concepts each; the generator keeps what satisfies the constraints within 200,000 draws -- final counts in BOOL_REPORT.json;
fresh nonce names unused in o1/o2/renamings):
  SC  conjunction            S = has(A) and has(B)
  SN  conjunction + negation  S = has(A) and not has(B)
  SX  nested / mixed          S = has(A) and (has(B) or has(C)) and not has(D)   or   S = scene(S1) and not has(E)
A, B, ... are drawn from o1 user concepts (nonce and redefined real words) and COCO leaves with a fixed RNG; a concept is kept only if its DEV
positive rate is in [0.10, 0.60] (so both answers occur), its formula is not a commuted duplicate of an earlier one, and no operand is used more than 3 times, and every negation
and every disjunct changes the DEV positive rate by >= 3 points (non-vacuous connectives); SX has 5 concepts of each form; OR-form operands are drawn
from concepts present in >= 30% (A) / >= 12% (B, C) of DEV images. Questions: SAME DEV(150)/TEST(300) images as OntoControl-COCO; per image up to 6 yes + 6
no questions, balanced. Writes ontocontrol/user_ontology_bool.json (o1 object concepts + scene concepts) and {dev,test}_user_bool.jsonl."""
import json, os, random, zipfile, collections
D = os.environ["GROUND_DATA"]; W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
U = json.load(open(f"{O}/user_ontology.json"))
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; GOLD = collections.defaultdict(set)
for a_ in inst["annotations"]: GOLD[a_["image_id"]].add(cn[a_["category_id"]])
imgs = {sp: {} for sp in ("dev", "test")}
for sp in ("dev", "test"):
    for l in open(f"{O}/{sp}_user.jsonl"): q = json.loads(l); imgs[sp][q["image_id"]] = q["file"]
used = set(U) | set(json.load(open(f"{O}/LEXICAL_RENAMES.json")).values()) | set(json.load(open(f"{O}/NEUTRAL_RENAMES.json")).values())
for f in ("user_ontology_o2.json", "user_ontology_o2_lex.json", "user_ontology_o2_neu.json"): used |= set(json.load(open(f"{O}/{f}")))
SYL = ["ka", "lo", "mi", "nu", "pe", "ri", "sa", "to", "vu", "ze", "bri", "dro", "fle", "gru", "plo", "sni", "tra", "wex", "yol", "quo"]
rng = random.Random(20261012)
def nonce():
    while True:
        n = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3])))
        if n not in used and n not in COCO: used.add(n); return n
def leaves(c): return set(U[c]["members"]) if c in U else {c}
def ev(phi, P, S):
    k = next(iter(phi))
    if k == "has": return bool(leaves(phi["has"]) & P)
    if k == "not": return not ev(phi["not"], P, S)
    if k == "and": return all(ev(x, P, S) for x in phi["and"])
    if k == "or": return any(ev(x, P, S) for x in phi["or"])
    if k == "scene": return ev(S[phi["scene"]]["formula"], P, S)
POOL = sorted(U) + COCO
def rate(phi, S): return sum(ev(phi, GOLD[i], S) for i in imgs["dev"]) / len(imgs["dev"])
SC = {}; SEEN = set(); USE = collections.Counter()
def canon(phi):
    k = next(iter(phi))
    if k in ("and", "or"): return (k, tuple(sorted(canon(x) for x in phi[k])))
    if k == "not": return ("not", canon(phi["not"]))
    return (k, phi[k])
def operands(phi):
    k = next(iter(phi))
    if k in ("and", "or"): return [o for x in phi[k] for o in operands(x)]
    if k == "not": return operands(phi["not"])
    return [phi[k]] if k == "has" else []
QUOTA = {"or": 5, "ref": 5}
FREQ = {th: [c for c in POOL if sum(bool(leaves(c) & GOLD[i]) for i in imgs["dev"]) / len(imgs["dev"]) >= th] for th in (0.12, 0.30)}
for fam, n_target in (("SC", 10), ("SN", 10), ("SX", 10)):
    made = 0; tries = 0
    while made < n_target and tries < 200000:
        tries += 1; A, B, C_, D_ = rng.sample(POOL, 4)
        if len({frozenset(leaves(x)) for x in (A, B, C_, D_)}) < 4 or leaves(A) & leaves(B): continue
        if fam == "SC": phi = {"and": [{"has": A}, {"has": B}]}
        elif fam == "SN": phi = {"and": [{"has": A}, {"not": {"has": B}}]}
        else:
            prev = [k for k, v in SC.items() if v["family"] in ("SC", "SN")]
            form = "ref" if QUOTA["ref"] > 0 and (QUOTA["or"] == 0 or tries % 2) else "or"
            if form == "or":                                                               # OR form: operands drawn from frequent concepts so both answers occur
                A = rng.choice(FREQ[0.30]); B, C_ = rng.sample(FREQ[0.12], 2)
                if len({frozenset(leaves(x)) for x in (A, B, C_, D_)}) < 4 or leaves(A) & (leaves(B) | leaves(C_)): continue
            if form == "ref":
                phi = {"and": [{"scene": rng.choice(prev)}, {"not": {"has": D_}}]}
            else:
                if leaves(D_) & (leaves(A) | leaves(B) | leaves(C_)): continue
                phi = {"and": [{"has": A}, {"or": [{"has": B}, {"has": C_}]}, {"not": {"has": D_}}]}
        if canon(phi) in SEEN or any(USE[o] >= 3 for o in operands(phi)): continue      # no duplicate formulas; each operand used <= 3 times
        r = rate(phi, SC)
        if not (0.10 <= r <= 0.60): continue
        # every negation and every disjunct must matter on DEV (>= 3 points), otherwise the connective is vacuous
        def drop(ph, path):
            if not path: return None
            k = next(iter(ph)); i = path[0]; items = [x for j, x in enumerate(ph[k]) if j != i] if len(path) == 1 else [drop(x, path[1:]) if j == i else x for j, x in enumerate(ph[k])]
            return {k: items}
        vac = False
        for i, x in enumerate(phi["and"]):
            if "not" in x and abs(rate(drop(phi, [i]), SC) - r) < 0.03: vac = True
            if "or" in x:
                for j in range(len(x["or"])):
                    alt = dict(phi); alt = {"and": [y if yi != i else {"or": [z for zj, z in enumerate(x["or"]) if zj != j]} for yi, y in enumerate(phi["and"])]}
                    if abs(rate(alt, SC) - r) < 0.03: vac = True
        if vac: continue
        SEEN.add(canon(phi)); USE.update(operands(phi))
        if fam == "SX": QUOTA[form] -= 1
        SC[nonce()] = {"family": fam, "formula": phi, "dev_positive_rate": round(r, 3)}; made += 1
onto = {k: dict(v) for k, v in U.items()}
for k, v in SC.items(): onto[k] = {"family": v["family"], "formula": v["formula"], "scene": True, "dev_positive_rate": v["dev_positive_rate"]}
rep = {"n_scene": len(SC), "families": dict(collections.Counter(v["family"] for v in SC.values()))}
for sp in ("dev", "test"):
    out = []
    for iid, fn in sorted(imgs[sp].items()):
        r_ = random.Random(f"bool|{iid}"); ys, ns = [], []
        for k, v in SC.items():
            g = ev(v["formula"], GOLD[iid], SC)
            (ys if g else ns).append({"image_id": iid, "file": fn, "category": k, "family": v["family"], "gold": g, "conflict": False})
        r_.shuffle(ys); r_.shuffle(ns); m = min(6, len(ys), len(ns)); out += ys[:m] + ns[:m]
    with open(f"{O}/{sp}_user_bool.jsonl", "w") as f:
        for x in out: f.write(json.dumps(x) + "\n")
    rep[sp] = {"n_q": len(out), "yes": sum(x["gold"] for x in out), "by_family": dict(collections.Counter(x["family"] for x in out))}
json.dump(onto, open(f"{O}/user_ontology_bool.json", "w"), indent=1); json.dump(rep, open(f"{O}/BOOL_REPORT.json", "w"), indent=1)
print(json.dumps(rep, indent=1)); print({k: v["formula"] for k, v in list(SC.items())[:6]})
