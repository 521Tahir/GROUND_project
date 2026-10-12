"""W7: paired comparison of GROUND-ONTO and the strongest compiler (B2-32B-CoT), both with the SAME leaf evidence and decision rule
(original A0 evidence and the DEV-selected V1 A4 evidence). For each TEST question:
  outcome cell (both correct / ONTO only / CoT only / both wrong);
  compilation status of the CoT list for that category (exact / missing members / extra members);
  error attribution: an error of a method whose compiled list equals the reasoner's is a VISUAL (leaf-grounding) error; otherwise, if the
  method answers differently from what it would answer with the exact list (same evidence, same threshold), it is a LOGICAL (compilation) error.
Breakdowns by family/depth and edited categories; exact McNemar test on the discordant pairs; image-clustered bootstrap CI of the difference.
Writes results/TABLE_DATA/paired_vs_compiler.json."""
import json, math, collections, random
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; O = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])   # evidence + calibrators (DEV only)
def fit_tau(scores, gold):
    c = sorted(set(round(x, 4) for x in scores)); P = sorted(zip(scores, gold)); n = len(P); npos = sum(gold); bt, ba, i, nl, pl = None, -1, 0, 0, 0
    for t in c:
        while i < n and P[i][0] <= t: pl += P[i][1]; nl += (not P[i][1]); i += 1
        if nl + npos - pl > ba: ba, bt = nl + npos - pl, t
    return bt
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)
OUT = {}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages"), ("_lex", "o1-misleading"), ("_o2_lex", "o2-misleading")):
    try:
        U = json.load(open(f"{O}/user_ontology{sfx}.json")); LC = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot.json"))
    except FileNotFoundError: continue
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    lm = lambda q: LC.get(f"user:{q['category']}", {}).get("members") or []
    rm = lambda q: U[q["category"]]["members"]
    res = {}
    for ev, sc in (("A0", lambda i, c: s_f(i, c)), ("A4", lambda i, c: prob(CAL2, feat2, i, c))):
        f_on = lambda q: max(sc(q["image_id"], c) for c in rm(q)); f_cot = lambda q: max((sc(q["image_id"], c) for c in lm(q)), default=-99.0)
        t_on = fit_tau([f_on(q) for q in qd], [q["gold"] for q in qd]); t_cot = fit_tau([f_cot(q) for q in qd], [q["gold"] for q in qd])
        on = [f_on(q) > t_on for q in qt]; cot = [f_cot(q) > t_cot for q in qt]; cot_exact = [f_on(q) > t_cot for q in qt]   # CoT's threshold, exact list
        g = [q["gold"] for q in qt]; co = [a == b for a, b in zip(on, g)]; cc = [a == b for a, b in zip(cot, g)]
        cells = collections.Counter((a, b) for a, b in zip(co, cc))
        comp = ["exact" if sorted(lm(q)) == sorted(rm(q)) else ("missing" if set(rm(q)) - set(lm(q)) and not set(lm(q)) - set(rm(q)) else ("extra" if set(lm(q)) - set(rm(q)) and not set(rm(q)) - set(lm(q)) else "both")) for q in qt]
        att = collections.Counter()
        for i in range(len(qt)):
            if not cc[i]: att["CoT visual" if comp[i] == "exact" or cot[i] == cot_exact[i] else "CoT logical"] += 1
            if not co[i]: att["ONTO visual"] += 1
        fam = collections.defaultdict(lambda: [0, 0, 0])
        for i, q in enumerate(qt):
            k = q["family"]; fam[k][0] += 1; fam[k][1] += co[i]; fam[k][2] += cc[i]
        ims = sorted({q["image_id"] for q in qt}); ix = {m: j for j, m in enumerate(ims)}; kk = np.array([ix[q["image_id"]] for q in qt])
        da = np.bincount(kk, weights=np.array(co, float), minlength=len(ims)); db = np.bincount(kk, weights=np.array(cc, float), minlength=len(ims)); nn = np.bincount(kk, minlength=len(ims))
        dr = np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims))); d = 100 * (da - db)[dr].sum(1) / nn[dr].sum(1)
        res[ev] = {"acc_onto": 100 * sum(co) / len(g), "acc_cot": 100 * sum(cc) / len(g), "both_correct": cells[(True, True)], "onto_only": cells[(True, False)],
                   "cot_only": cells[(False, True)], "both_wrong": cells[(False, False)], "mcnemar_p": mcnemar(cells[(True, False)], cells[(False, True)]),
                   "delta": 100 * (sum(co) - sum(cc)) / len(g), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                   "questions_with_exact_cot_list": 100 * sum(c == "exact" for c in comp) / len(comp), "compile_status": dict(collections.Counter(comp)),
                   "error_attribution": dict(att), "by_family": {k: {"n": v[0], "onto": 100 * v[1] / v[0], "cot": 100 * v[2] / v[0]} for k, v in fam.items()}}
    cats = {k: v for k, v in LC.items() if k.startswith("user:")}
    res["category_exact"] = f"{sum(v['exact'] for v in cats.values())}/{len(cats)}"
    OUT[name] = res
json.dump(OUT, open(V1 + "/results/TABLE_DATA/paired_vs_compiler.json", "w"), indent=1)
for n, r in OUT.items():
    for ev in ("A0", "A4"):
        x = r[ev]; print(f"{n:15s} {ev} ONTO {x['acc_onto']:.1f} CoT {x['acc_cot']:.1f} delta {x['delta']:+.2f} {[round(v,2) for v in x['ci']]} cells ++{x['both_correct']} +-{x['onto_only']} -+{x['cot_only']} --{x['both_wrong']} McNemar p={x['mcnemar_p']:.3g} exact-list-q {x['questions_with_exact_cot_list']:.0f}% att {x['error_attribution']}")
    print("   categories compiled exactly by CoT:", r["category_exact"])
