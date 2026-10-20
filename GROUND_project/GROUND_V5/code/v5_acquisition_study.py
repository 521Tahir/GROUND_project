"""V5 acquisition study on Bool-V3 TEST with the cached V3 evidence (CPU). Every policy stops exactly when the supervaluation value is
determinate (Algorithm 2), so every policy returns the full-evidence answer (Theorem 7) and policies differ only in the number of MLLM leaf
queries. Oracle = the V3 banded leaf decisions (same setting as HV3-1, so the V3 numbers 15.14 / 13.00 / 10.7 are reproduced here).

Policies
  prevalence   DEV prevalence order (V2)
  proof        proof-guided (V3): a leaf on which the two SAT models differ, most prevalent first
  eig          greedy information gain under DEV-prevalence priors (V3 exploratory, best in the V3 report)
  settle       greedy probability that the value becomes determinate after the query, DEV-prevalence prior
  eig_det      NEW: information gain under an IMAGE-CONDITIONAL prior taken from the cheap detector pass that the two-source pipeline
               already runs (P(leaf decision = T | OWLv2 score), binned on DEV); the expensive MLLM queries are guided by the cheap source
  settle_det   NEW: settle probability under the detector-conditioned prior
  proof_det    NEW: proof-guided restricted candidate set, ordered by detector-conditioned information gain (prior-free fallback kept)
Writes GROUND_V5/results/v5_acquisition_study.json."""
import json, os, sys, math, random, collections, time
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V5 = "/home/tahirahmad/GROUND_project/GROUND_V5"; sys.path.insert(0, V3 + "/code")
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3, _miss_leaf
from ground_onto.exact_sat import exact_value
src = open(V3 + "/code/evaluation/v3_heldout.py").read(); G = {}
exec(src[:src.index("# ======================= HV3-1")], G)
LEAVES, GOLD, DEC, REF, bd, bt, blo, bhi, OW, pboot = G["LEAVES"], G["GOLD"], G["DEC"], G["REF"], G["bd"], G["bt"], G["blo"], G["bhi"], G["OW"], G["pboot"]
devimgs = G["devimgs"]; imgs_b = [q["image_id"] for q in bt]; cats_b = [q["category"] for q in bt]
PREV = {c: float(np.mean([c in GOLD[i] for i in devimgs])) for c in LEAVES}
# ---- detector-conditioned prior P(decision | OWLv2 score), pooled over leaves, 20 quantile bins on DEV leaf instances ----
ds = np.array([OW[i].get(c, 0.0) for i in devimgs for c in LEAVES]); dd = [DEC(i, blo, bhi)[c] for i in devimgs for c in LEAVES]
edges = np.unique(np.quantile(ds, np.linspace(0, 1, 21))[1:-1]); nb = len(edges) + 1
cnt = np.zeros((nb, 3)) + 0.5
for s, d in zip(ds, dd): cnt[int(np.searchsorted(edges, s, side="right")), {T: 0, F: 1, U: 2}[d]] += 1
PB = cnt / cnt.sum(1, keepdims=True)                      # P(T), P(F), P(U) per bin
def det_prior(i, c):
    pt, pf, pu = PB[int(np.searchsorted(edges, OW[i].get(c, 0.0), side="right"))]; return pt / (pt + pf)
# ---- WMC with a per-question prior (external names free at 1/2 for the information measure) ----
def occ(f, acc):
    k = next(iter(f))
    if k == "leaf": acc[f["leaf"]] += 1
    elif k == "missing": acc["?" + f["missing"]] += 1
    elif k == "not": occ(f["not"], acc)
    else: [occ(x, acc) for x in f[k]]
    return acc
def tree_p(f, pr, fix):
    k = next(iter(f))
    if k == "leaf": return (1.0 if fix[f["leaf"]] else 0.0) if f["leaf"] in fix else pr[f["leaf"]]
    if k == "missing": v = "?" + f["missing"]; return (1.0 if fix[v] else 0.0) if v in fix else pr[v]
    if k == "not": return 1.0 - tree_p(f["not"], pr, fix)
    ps = [tree_p(x, pr, fix) for x in f[k]]; out = 1.0
    if k == "and":
        for x in ps: out *= x
        return out
    for x in ps: out *= 1.0 - x
    return 1.0 - out
def wmc(f, pr, fix):
    rep = sorted(v for v, n in occ(f, collections.Counter()).items() if n > 1 and v not in fix)
    if not rep: return tree_p(f, pr, fix)
    v = rep[0]; return pr[v] * wmc(f, pr, {**fix, v: True}) + (1 - pr[v]) * wmc(f, pr, {**fix, v: False})
H2 = lambda x: 0.0 if x <= 0 or x >= 1 else -(x * math.log2(x) + (1 - x) * math.log2(1 - x))
def lv(f, acc=None):
    acc = [] if acc is None else acc; k = next(iter(f))
    if k == "leaf":
        if f["leaf"] not in acc: acc.append(f["leaf"])
    elif k == "not": lv(f["not"], acc)
    elif k in ("and", "or"): [lv(x, acc) for x in f[k]]
    return acc
def acquire(f, full, strat, prior, rng, stats):
    L = lv(f); g = _miss_leaf(f); acq = {}; n = 0; st = lambda: {c: acq.get(c, U) for c in L}; v = eval3(f, st(), "exact")
    ext = {x: 0.5 for x in occ(g, collections.Counter()) if x.startswith("?")}; pr = {**{c: prior[c] for c in L}, **ext}
    order = sorted(L, key=lambda c: -PREV[c]) if strat != "random" else rng.sample(L, len(L))
    while v == U and len(acq) < len(L):
        rest = [c for c in L if c not in acq]; fix = {c: (d == T) for c, d in acq.items() if d != U}
        def gain(c):
            pf = wmc(g, pr, fix); return H2(pf) - (pr[c] * H2(wmc(g, pr, {**fix, c: True})) + (1 - pr[c]) * H2(wmc(g, pr, {**fix, c: False})))
        def settle(c):
            def det(fx): val = eval3(f, {**st(), **{x: (T if b else F) for x, b in fx.items()}}, "exact"); return val != U
            return pr[c] * det({c: True}) + (1 - pr[c]) * det({c: False})
        if strat in ("prevalence", "random"): nxt = next(c for c in order if c not in acq)
        elif strat in ("eig", "eig_det"): nxt = max(rest, key=lambda c: (round(gain(c), 12), pr[c]))
        elif strat in ("settle", "settle_det"): nxt = max(rest, key=lambda c: (round(settle(c), 12), round(gain(c), 12), pr[c]))
        elif strat in ("proof", "proof_det"):
            _, mt, mf = exact_value(g, st(), want_models=True); diff = [c for c in rest if mt.get(c) != mf.get(c)]
            if not diff: stats["fallback"] += 1
            if strat == "proof": nxt = max(diff, key=lambda c: PREV[c]) if diff else max(rest, key=lambda c: PREV[c])
            else: nxt = max(diff or rest, key=lambda c: (round(gain(c), 12), pr[c]))
        acq[nxt] = full[nxt]; n += 1; v = eval3(f, st(), "exact")
    return v, n
POL = ("prevalence", "random", "proof", "eig", "settle", "eig_det", "settle_det", "proof_det")
AQ = {s: [] for s in POL}; agree = collections.Counter(); stats = {s: collections.Counter() for s in POL}; t0 = time.time()
for k, q in enumerate(bt):
    f = REF[q["category"]]; full = DEC(q["image_id"], blo, bhi); refv = eval3(f, full, "exact")
    for s in POL:
        prior = {c: det_prior(q["image_id"], c) for c in LEAVES} if s.endswith("_det") else PREV
        v, n = acquire(f, full, s, prior, random.Random(f"{q['image_id']}|{q['category']}"), stats[s]); AQ[s].append(n); agree[s] += (v == refv)
    if (k + 1) % 400 == 0: print(k + 1, {s: round(float(np.mean(v)), 2) for s, v in AQ.items()}, f"{time.time() - t0:.0f}s", flush=True)
exh = float(np.mean([len(lv(REF[q["category"]])) for q in bt]))
OUT = {"setting": "Bool-V3 TEST, V3 banded decisions as the evidence oracle (HV3-1 setting)", "n": len(bt), "all_leaves_mean": exh,
       "policies": {s: {"mean_queries": float(np.mean(v)), "agree_with_full_evidence": f"{agree[s]}/{len(bt)}", "proof_fallbacks": stats[s].get("fallback", 0)} for s, v in AQ.items()}}
def saving(a, b):   # queries(a) - queries(b), image-clustered bootstrap (as HV3-1)
    d = (np.array(AQ[a], float) - np.array(AQ[b], float)) / 100.0; r = pboot(d, imgs_b, cats_b, twoway=False); return {"mean": r["delta"], "ci95": r["ci95"], "p_one_sided": r["p_one_sided"]}
OUT["savings"] = {"eig_det_vs_eig": saving("eig", "eig_det"), "settle_det_vs_eig": saving("eig", "settle_det"), "proof_det_vs_eig": saving("eig", "proof_det"),
                  "eig_det_vs_proof": saving("proof", "eig_det"), "proof_vs_prevalence": saving("prevalence", "proof")}
OUT["detector_prior"] = {"bins": int(nb), "P_T_per_bin": PB[:, 0].round(4).tolist(), "P_U_per_bin": PB[:, 2].round(4).tolist()}
os.makedirs(V5 + "/results", exist_ok=True); json.dump(OUT, open(V5 + "/results/v5_acquisition_study.json", "w"), indent=1)
print(json.dumps(OUT["policies"], indent=1)); print(json.dumps(OUT["savings"], indent=1)); print("wrote", V5 + "/results/v5_acquisition_study.json")
