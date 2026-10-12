"""(1) Five-checkpoint uncertainty for the V1 rule (W9): for each GROUND evidence checkpoint gx23_s{0..4} the A4 calibrators and every DEV
threshold are refitted on DEV with THAT checkpoint's evidence, then TEST is scored once. Reports mean +- SD over checkpoints for A0, A4 and
B2-32B-CoT + A4 evidence on o1, o2, WordNet and Open Images. (OWLv2 and plain-Qwen evidence do not depend on the checkpoint.)
(2) Full Open Images table (W3): every baseline with its own DEV threshold, seed-0 evidence for evidence-based rows, paired image-clustered
bootstrap vs GROUND-ONTO (A4) and Holm over the comparisons in this table.
Writes results/TABLE_DATA/seeds_v1.json and results/TABLE_DATA/openimages.json."""
import json, os, math
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
HEAD = open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0]
src = open(V1 + "/code/v1_name_intervention.py").read(); TOOLS = src[src.index("def fit_tau"):src.index("OUT = {}")]
BENCH = (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages"))
SEEDS = {}
for seed in range(5):
    g = {}; exec(HEAD.replace("leafscores_fast_gx23_s0", f"leafscores_fast_gx23_s{seed}"), g); exec(TOOLS, g)
    for sfx, name in BENCH:
        O = g["O"]; U = json.load(open(f"{O}/user_ontology{sfx}.json"))
        qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
        qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
        S = {"A0": lambda q, c: g["s_f"](q["image_id"], c), "A4": lambda q, c: g["prob"](g["CAL2"], g["feat2"], q["image_id"], c)}
        LC = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot.json")) if os.path.exists(f"{O}/llm_compiled{sfx}_32b_cot.json") else None
        for ev, sc in S.items():
            rows = [("GROUND-ONTO", lambda q: U[q["category"]]["members"])] + ([("B2-32B-CoT", lambda q: LC.get(f"user:{q['category']}", {}).get("members") or [])] if LC else [])
            for meth, mem in rows:
                f = lambda q: max((sc(q, c) for c in mem(q)), default=-99.0); t = g["fit_tau"]([f(q) for q in qd], [q["gold"] for q in qd])
                SEEDS.setdefault(name, {}).setdefault(f"{meth} ({ev})", []).append(100 * np.mean([(f(q) > t) == q["gold"] for q in qt]))
OUTS = {n: {m: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "per_seed": v} for m, v in R.items()} for n, R in SEEDS.items()}
json.dump(OUTS, open(V1 + "/results/TABLE_DATA/seeds_v1.json", "w"), indent=1)
for n, R in OUTS.items(): print(n, {m: f"{v['mean']:.2f}±{v['sd']:.2f}" for m, v in R.items()})
# ---------------- (2) Open Images full table ----------------
g = {}; exec(HEAD, g); exec(TOOLS, g); O = g["O"]; sfx = "_oi"
U = json.load(open(f"{O}/user_ontology{sfx}.json"))
B = {sp: {(q["image_id"], q["category"]): q for q in (json.loads(l) for l in open(f"{O}/baselines_{sp}_user{sfx}.jsonl"))} for sp in ("dev", "test")}
qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
assert all((q["image_id"], q["category"]) in B["test"] for q in qt) and all((q["image_id"], q["category"]) in B["dev"] for q in qd)
K = lambda q: (q["image_id"], q["category"])
M = {}
for nm, fld in (("B0 (no definition)", "m_B0"), ("B1 (rules in context; KG/Ontology-RAG)", "m_B1_rules"), ("B1-c (member list in context)", "m_B1_compiled")):
    M[nm] = (lambda q, fld=fld, sp="x": None, fld)
def pred_baseline(fld):
    t = g["fit_tau"]([B["dev"][K(q)][fld] for q in qd], [q["gold"] for q in qd]); return [B["test"][K(q)][fld] > t for q in qt]
def pred_ev(mem, sc):
    f = lambda q: max((sc(q["image_id"], c) for c in mem(q)), default=-99.0); t = g["fit_tau"]([f(q) for q in qd], [q["gold"] for q in qd]); return [f(q) > t for q in qt]
A0 = lambda i, c: g["s_f"](i, c); A4 = lambda i, c: g["prob"](g["CAL2"], g["feat2"], i, c); PQ = lambda i, c: g["PQ"][i][c]
OWL = lambda i, c: g["OW"][i].get(c, 0.0)
P = {nm: pred_baseline(fld) for nm, (_, fld) in M.items()}
for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
    p = f"{O}/llm_compiled{sfx}{suf}.json"
    if not os.path.exists(p): continue
    C = json.load(open(p)); mem = lambda q, C=C: C.get(f"user:{q['category']}", {}).get("members") or []
    P[f"{tag} + A0 evidence"] = pred_ev(mem, A0); P[f"{tag} + A4 evidence"] = pred_ev(mem, A4)
    P[f"_{tag} exact"] = f"{sum(bool(v['exact']) for k, v in C.items() if k.startswith('user:'))}/{len(U)}"
um = lambda q: U[q["category"]]["members"]
P["OWLv2 detector only (compiled leaves)"] = pred_ev(um, OWL); P["plain-Qwen verify-only (compiled leaves)"] = pred_ev(um, PQ)
P["GROUND-ONTO (A0, original)"] = pred_ev(um, A0); P["GROUND-ONTO (A4, V1)"] = pred_ev(um, A4)
gold = [q["gold"] for q in qt]; imgs = [q["image_id"] for q in qt]; ks = [len(um(q)) for q in qt]
ref = [a == b for a, b in zip(P["GROUND-ONTO (A4, V1)"], gold)]
OUT = {"n_test": len(qt), "n_dev": len(qd), "n_categories": len(U), "methods": {}}
pv = {}
for m, p in P.items():
    if m.startswith("_"): OUT[m[1:]] = p; continue
    c = [a == b for a, b in zip(p, gold)]
    r = {"acc": 100 * np.mean(c), "by_k": {f"{lo}-{hi}": 100 * np.mean([c[i] for i in range(len(c)) if lo <= ks[i] <= hi]) for lo, hi in ((1, 2), (3, 5), (6, 99)) if any(lo <= k <= hi for k in ks)},
         "fpr": 100 * np.mean([p[i] for i in range(len(c)) if not gold[i]]), "fnr": 100 * np.mean([not p[i] for i in range(len(c)) if gold[i]])}
    if m != "GROUND-ONTO (A4, V1)":
        ims = sorted(set(imgs)); ix = {x: j for j, x in enumerate(ims)}; kk = np.array([ix[x] for x in imgs])
        d = np.bincount(kk, weights=np.array(ref, float) - np.array(c, float), minlength=len(ims)); nn = np.bincount(kk, minlength=len(ims))
        bs = 100 * d[np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims)))].sum(1) / nn[np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims)))].sum(1)
        obs = 100 * d.sum() / nn.sum(); p_ = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))); p_ = max(p_, 1e-4)
        r.update({"delta_onto_minus": obs, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": float(p_)}); pv[m] = p_
    OUT["methods"][m] = r
order = sorted(pv, key=pv.get); mh = len(order); run = 0.0
for i, m in enumerate(order): run = max(run, min(1.0, (mh - i) * pv[m])); OUT["methods"][m]["p_holm"] = run
json.dump(OUT, open(V1 + "/results/TABLE_DATA/openimages.json", "w"), indent=1)
for m, r in OUT["methods"].items(): print(f"  {m:45s} acc {r['acc']:.1f} fpr {r['fpr']:.1f} fnr {r['fnr']:.1f}" + (f"  Δ {r['delta_onto_minus']:+.2f} {[round(x, 2) for x in r['ci']]} p_holm {r['p_holm']:.3g}" if 'ci' in r else ""))
print({k: v for k, v in OUT.items() if k != "methods"})
