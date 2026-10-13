"""M4: CHiLS-style baseline (Novack et al., 2023, adapted) on the HISTORICAL flat benchmarks. The confirmatory Retail rows are in v2_heldout.py.
CHiLS scores a class by its best subclass and optionally reweights by the superclass score. Here every variant uses the SAME calibrated leaf evidence
as GROUND-ONTO (A4, V1 evidence), with its own DEV threshold, and is evaluated on TEST once:
  CHiLS-name      subclasses from Qwen2.5-32B given only the category NAME (ontocontrol/chils_subclasses.json): CHiLS without a hierarchy;
  CHiLS-name+rw   the same, x sigma(m_B0) (the MLLM's superclass yes/no probability for the name);
  CHiLS-hier+rw   the compiled leaves (CHiLS given the user hierarchy) x sigma(m_B0); without rw this is exactly GROUND-ONTO (A4, V1).
Name-only subclasses are scored against the compiled definition (exact-set rate). The paired image-clustered bootstrap is against GROUND-ONTO (A4, V1).
Writes GROUND_V2/results/TABLE_DATA/chils.json."""
import json, math
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"
HEAD = open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0]
src = open(V1 + "/code/v1_name_intervention.py").read(); TOOLS = src[src.index("def fit_tau"):src.index("OUT = {}")]
g = {}; exec(HEAD, g); exec(TOOLS, g); O = g["O"]
A4 = lambda i, c: g["prob"](g["CAL2"], g["feat2"], i, c)
sig = lambda z: 1 / (1 + math.exp(-z))
CH = json.load(open(f"{O}/chils_subclasses.json"))
OUT = {}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages"), ("_lex", "o1-misleading"), ("_o2_lex", "o2-misleading")):
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); S = CH.get(sfx, {})
    if not all(q in S for q in U): OUT[name] = {"missing_subclass_sets": sorted(set(U) - set(S))}; continue
    B = {sp: {(q["image_id"], q["category"]): q for q in (json.loads(l) for l in open(f"{O}/baselines_{sp}_user{sfx}.jsonl"))} for sp in ("dev", "test")}
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
    K = lambda q: (q["image_id"], q["category"])
    def method(mem, rw):
        def sc(q, sp):
            m = max((A4(q["image_id"], c) for c in mem(q["category"])), default=0.0)
            return m * sig(B[sp][K(q)]["m_B0"]) if rw else m
        t = g["fit_tau"]([sc(q, "dev") for q in qd], [q["gold"] for q in qd]); return [sc(q, "test") > t for q in qt]
    nm = lambda c: S[c]["members"]; hm = lambda c: U[c]["members"]
    P = {"GROUND-ONTO (A4, V1)": method(hm, False), "CHiLS-name": method(nm, False), "CHiLS-name+rw": method(nm, True), "CHiLS-hier+rw": method(hm, True)}
    gold = [q["gold"] for q in qt]; imgs = [q["image_id"] for q in qt]; conf = [bool(q.get("conflict")) for q in qt]
    ims = sorted(set(imgs)); ix = {x: j for j, x in enumerate(ims)}; kk = np.array([ix[x] for x in imgs]); nn = np.bincount(kk, minlength=len(ims))
    R_ = np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims)))
    ref = np.array([a == b for a, b in zip(P["GROUND-ONTO (A4, V1)"], gold)], float)
    R = {"n_test": len(qt), "n_categories": len(U), "name_only_exact_sets": f"{sum(set(nm(c)) == set(hm(c)) for c in U)}/{len(U)}",
         "name_only_mean_jaccard": float(np.mean([len(set(nm(c)) & set(hm(c))) / max(1, len(set(nm(c)) | set(hm(c)))) for c in U])), "methods": {}}
    for m, p in P.items():
        c = np.array([a == b for a, b in zip(p, gold)], float)
        r = {"acc": 100 * c.mean(), "conflict_acc": 100 * np.mean([c[i] for i in range(len(c)) if conf[i]]) if any(conf) else None,
             "fpr": 100 * np.mean([a for a, b in zip(p, gold) if not b]), "fnr": 100 * np.mean([not a for a, b in zip(p, gold) if b])}
        if m != "GROUND-ONTO (A4, V1)":
            d = ref - c; s = np.bincount(kk, weights=d, minlength=len(ims)); bs = 100 * s[R_].sum(1) / nn[R_].sum(1)
            r.update({"delta_ground_minus": 100 * d.mean(), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "p": float(max(1e-4, min(1, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))))})
        R["methods"][m] = r
    ps = sorted((k for k in R["methods"] if "p" in R["methods"][k]), key=lambda k: R["methods"][k]["p"]); mx = 0
    for j, k in enumerate(ps): mx = max(mx, min(1.0, (len(ps) - j) * R["methods"][k]["p"])); R["methods"][k]["p_holm"] = mx
    OUT[name] = R
    print(name, R["name_only_exact_sets"], {m: round(r["acc"], 2) for m, r in R["methods"].items()})
json.dump(OUT, open(V2 + "/results/TABLE_DATA/chils.json", "w"), indent=1)
