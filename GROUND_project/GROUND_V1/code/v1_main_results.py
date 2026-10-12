"""Main V1 results table (W3/W4/W9): o1, o2, WordNet, Open Images and both misleading-name variants, ONE code path for every method.
Each method gets its own DEV threshold; evidence-based rows use checkpoint gx23_s0 evidence (checkpoint spread in seeds_v1.json); TEST once.
Paired image-clustered bootstrap (10,000) vs GROUND-ONTO (A4) with Holm within each benchmark.
Writes results/TABLE_DATA/main_results.json (supersedes the Open Images-only openimages.json)."""
import json, os
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
HEAD = open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0]
src = open(V1 + "/code/v1_name_intervention.py").read(); TOOLS = src[src.index("def fit_tau"):src.index("OUT = {}")]
g = {}; exec(HEAD, g); exec(TOOLS, g); O = g["O"]
A0 = lambda i, c: g["s_f"](i, c); A4 = lambda i, c: g["prob"](g["CAL2"], g["feat2"], i, c); PQ = lambda i, c: g["PQ"][i][c]; OWL = lambda i, c: g["OW"][i].get(c, 0.0)
MAIN = {}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages"), ("_lex", "o1-misleading"), ("_o2_lex", "o2-misleading")):
    U = json.load(open(f"{O}/user_ontology{sfx}.json"))
    B = {sp: {(q["image_id"], q["category"]): q for q in (json.loads(l) for l in open(f"{O}/baselines_{sp}_user{sfx}.jsonl"))} for sp in ("dev", "test")}
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in g["LF"] and q["image_id"] in g["OW"]]
    assert all((q["image_id"], q["category"]) in B["test"] for q in qt) and all((q["image_id"], q["category"]) in B["dev"] for q in qd), name
    K = lambda q: (q["image_id"], q["category"])
    def pred_baseline(fld):
        t = g["fit_tau"]([B["dev"][K(q)][fld] for q in qd], [q["gold"] for q in qd]); return [B["test"][K(q)][fld] > t for q in qt]
    def pred_ev(mem, sc):
        f = lambda q: max((sc(q["image_id"], c) for c in mem(q)), default=-99.0); t = g["fit_tau"]([f(q) for q in qd], [q["gold"] for q in qd]); return [f(q) > t for q in qt]
    P = {"B0 (no definition)": pred_baseline("m_B0"), "B1 (rules in context; KG/Ontology-RAG)": pred_baseline("m_B1_rules"),
         "B1-c (member list in context)": pred_baseline("m_B1_compiled")}
    for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
        p = f"{O}/llm_compiled{sfx}{suf}.json"
        if not os.path.exists(p): continue
        C = json.load(open(p)); mem = lambda q, C=C: C.get(f"user:{q['category']}", {}).get("members") or []
        P[f"{tag} + A0 evidence"] = pred_ev(mem, A0); P[f"{tag} + A4 evidence"] = pred_ev(mem, A4)
        P[f"_{tag} exact"] = f"{sum(bool(v['exact']) for k, v in C.items() if k.startswith('user:'))}/{len(U)}"
    um = lambda q: U[q["category"]]["members"]
    P["OWLv2 detector only (compiled leaves)"] = pred_ev(um, OWL); P["plain-Qwen verify-only (compiled leaves)"] = pred_ev(um, PQ)
    P["GROUND-ONTO (A0, original)"] = pred_ev(um, A0); P["GROUND-ONTO (A4, V1)"] = pred_ev(um, A4)
    gold = [q["gold"] for q in qt]; imgs = [q["image_id"] for q in qt]; conf = [bool(q.get("conflict")) for q in qt]
    ref = [a == b for a, b in zip(P["GROUND-ONTO (A4, V1)"], gold)]
    OUT = {"n_test": len(qt), "n_dev": len(qd), "n_categories": len(U), "n_conflict": sum(conf), "methods": {}}
    ims = sorted(set(imgs)); ix = {x: j for j, x in enumerate(ims)}; kk = np.array([ix[x] for x in imgs]); nn = np.bincount(kk, minlength=len(ims))
    R_ = np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims))); pv = {}
    for m, p in P.items():
        if m.startswith("_"): OUT[m[1:]] = p; continue
        c = [a == b for a, b in zip(p, gold)]
        r = {"acc": 100 * np.mean(c), "acc_conflict": 100 * np.mean([c[i] for i in range(len(c)) if conf[i]]) if any(conf) else None,
             "by_family": {f: 100 * np.mean([c[i] for i in range(len(c)) if qt[i]["family"] == f]) for f in sorted({q["family"] for q in qt})},
             "fpr": 100 * np.mean([p[i] for i in range(len(c)) if not gold[i]]), "fnr": 100 * np.mean([not p[i] for i in range(len(c)) if gold[i]])}
        if m != "GROUND-ONTO (A4, V1)":
            d = np.bincount(kk, weights=np.array(ref, float) - np.array(c, float), minlength=len(ims)); bs = 100 * d[R_].sum(1) / nn[R_].sum(1)
            p_ = max(1e-4, min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))))
            r.update({"delta_onto_minus": 100 * d.sum() / nn.sum(), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": float(p_)}); pv[m] = p_
        OUT["methods"][m] = r
    run = 0.0
    for i, m in enumerate(sorted(pv, key=pv.get)): run = max(run, min(1.0, (len(pv) - i) * pv[m])); OUT["methods"][m]["p_holm_within_benchmark"] = run
    MAIN[name] = OUT
json.dump(MAIN, open(V1 + "/results/TABLE_DATA/main_results.json", "w"), indent=1)
for n, OUT in MAIN.items():
    print("==", n, {k: v for k, v in OUT.items() if k != "methods"})
    for m, r in OUT["methods"].items():
        print(f"  {m:45s} acc {r['acc']:.1f}" + (f" conf {r['acc_conflict']:.1f}" if r['acc_conflict'] is not None else "") +
              (f"  Δ {r['delta_onto_minus']:+.2f} {[round(x, 2) for x in r['ci']]} p_holm {r['p_holm_within_benchmark']:.3g}" if 'ci' in r else ""))
