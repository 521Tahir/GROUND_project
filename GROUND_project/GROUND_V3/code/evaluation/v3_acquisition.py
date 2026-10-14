"""V3 Phase 3.2 (research hypothesis, not assumed): proof-guided visual-evidence acquisition.

Setting. Evidence for a leaf is acquired one query at a time (one MLLM yes/no forward per leaf after the image prefill; scores are taken from
the cached evidence, so the simulation is exactly what an online run would observe). The current decision store contains the acquired leaves'
banded decisions; unacquired leaves are U. A strategy stops as soon as the EXACT value is determinate (T/F), or when every leaf of the formula
has been acquired. By information monotonicity (P4b: refining U leaves never flips T/F), every strategy that stops early returns exactly the
answer obtained with all evidence; this is also checked empirically for every question.

Strategies (all use the same exact evaluator and stopping rule; only the next-leaf choice differs):
  exhaustive   acquire every leaf of the formula (V2 non-sequential)
  prevalence   V2 order: leaves by DEV prevalence, most frequent first (V2 sequential evaluation)
  random       uniformly random order (seed per question)
  uncertainty  leaf whose DEV prevalence is closest to 0.5 first (a simple model-free "most informative" heuristic)
  proof        PROOF-GUIDED: take a SAT model of f and one of not-f consistent with the current store; acquire an unacquired leaf on which they
               disagree (ties broken by DEV prevalence); such a leaf exists whenever the value is U, because two completions that agree on every
               unacquired leaf would be identical.
Benchmarks: o1-Bool TEST (A4), Bool-V2 TEST (A4-plain), Retail-CLOSED TEST (flat), each with its V2 DEV band.
Writes GROUND_V3/results/TABLE_DATA/v3_acquisition.json."""
import json, sys, time, random, collections
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula, eval3, _miss_leaf
from ground_onto.exact_sat import exact_value
from ground_onto.semantics import T, F, U
_hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(_hs[:_hs.index("# ---------------- generic evaluation of one benchmark")], H)
G = {}; exec(open("/home/tahirahmad/GROUND_project/GROUND_V1/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0], G)
def leaves_of(f, acc=None):
    acc = [] if acc is None else acc; k = next(iter(f))
    if k == "leaf":
        if f["leaf"] not in acc: acc.append(f["leaf"])
    elif k == "not": leaves_of(f["not"], acc)
    elif k in ("and", "or"): [leaves_of(x, acc) for x in f[k]]
    return acc
def run_question(f, full_dec, prev, strategy, rng):
    L = leaves_of(f); g = _miss_leaf(f); acq = {}; queries = 0
    def state(): return {c: acq.get(c, U) for c in L}
    v = eval3(f, state(), "exact")
    order = {"prevalence": sorted(L, key=lambda c: -prev[c]), "random": rng.sample(L, len(L)), "uncertainty": sorted(L, key=lambda c: abs(prev[c] - 0.5)),
             "exhaustive": list(L)}.get(strategy)
    while (v == U or strategy == "exhaustive") and len(acq) < len(L):
        if strategy == "proof":
            _, mt, mf = exact_value(g, state(), want_models=True)
            diff = [c for c in L if c not in acq and mt.get(c) != mf.get(c)]
            nxt = max(diff, key=lambda c: prev[c]) if diff else next(c for c in sorted(L, key=lambda c: -prev[c]) if c not in acq)
        else: nxt = next(c for c in order if c not in acq)
        acq[nxt] = full_dec[nxt]; queries += 1; v = eval3(f, state(), "exact")
    return v, queries, len(L)
def bench(name, onto, qfile, prob, lo, hi, ok, prev):
    U_ = json.load(open(onto)); C = Compiler({k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U_.items()}, H["LEAVES"])
    res = {s: {"queries": [], "agree": 0, "ms": 0.0} for s in ("exhaustive", "prevalence", "random", "uncertainty", "proof")}; n = 0; nleaves = []; final_u = 0
    for q in map(json.loads, open(qfile)):
        if not ok(q): continue
        f = concept_formula(C, q["category"]); full = {c: (T if prob(q["image_id"], c) > hi else F if prob(q["image_id"], c) <= lo else U) for c in H["LEAVES"]}
        ref = eval3(f, full, "exact"); n += 1; final_u += (ref == U)
        for s in res:
            rng = random.Random(f"{q['image_id']}|{q['category']}"); t0 = time.perf_counter()
            v, k, nl = run_question(f, full, prev, s, rng); res[s]["ms"] += 1000 * (time.perf_counter() - t0)
            res[s]["queries"].append(k); res[s]["agree"] += (v == ref)
        nleaves.append(nl)
    out = {"n": n, "mean_formula_leaves": float(np.mean(nleaves)), "full_evidence_unknown": final_u, "strategies": {}}
    base = np.array(res["prevalence"]["queries"])
    for s, r in res.items():
        qs = np.array(r["queries"]); d = base - qs; idx = np.random.default_rng(0).integers(0, n, size=(10000, n)); bs = d[idx].mean(1)
        out["strategies"][s] = {"mean_queries": float(qs.mean()), "median_queries": float(np.median(qs)), "agree_with_full_evidence": f"{r['agree']}/{n}",
                                "mean_ms": r["ms"] / n, "saving_vs_prevalence_mean": float(d.mean()), "saving_vs_prevalence_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                "questions_fewer_than_prevalence": int((d > 0).sum()), "questions_more_than_prevalence": int((d < 0).sum())}
    print(name, json.dumps({k: (v if k != "strategies" else {s: (round(x["mean_queries"], 3), x["agree_with_full_evidence"]) for s, x in v.items()}) for k, v in out.items()}), flush=True)
    return out
OUT = {"note": "simulation on cached evidence; question-level bootstrap of the query saving vs. the V2 prevalence order (10,000 resamples)"}
prevh = {c: float(np.mean([c in G["GOLD"][i] for i in G["dev_imgs"]])) for c in H["LEAVES"]}            # historical DEV prevalence
m3 = json.load(open(V2 + "/results/TABLE_DATA/m3_semantics.json"))["o1-Bool"]["v2_banded"]
OUT["o1-Bool"] = bench("o1-Bool", f"{H['O']}/user_ontology_bool.json", f"{H['O']}/test_user_bool.jsonl", lambda i, c: G["prob"](G["CAL2"], G["feat2"], i, c),
                       m3["lo"], m3["hi"], lambda q: q["image_id"] in G["LF"] and q["image_id"] in G["OW"], prevh)
h = json.load(open(V2 + "/results/TABLE_DATA/heldout.json")); devf = [i for i in H["J"]["dev"] if i in H["READY"]]
prevf = {c: float(np.mean([c in H["GOLD"][i] for i in devf])) for c in H["LEAVES"]}                     # fresh DEV prevalence
for bm, onto, sfx in (("Bool-V2", "user_ontology_boolv2.json", "_boolv2"), ("Retail-CLOSED", "user_ontology_retail_2021.json", "_retail_2021")):
    r = h[bm]["v2_rule"]
    OUT[bm] = bench(bm, f"{H['OV']}/{onto}", f"{H['OV']}/test_user{sfx}.jsonl", H["p"], r["lo"], r["hi"], lambda q: q["image_id"] in H["READY"], prevf)
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_acquisition.json", "w"), indent=1)
