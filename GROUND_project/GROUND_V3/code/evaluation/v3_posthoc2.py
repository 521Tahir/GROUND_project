"""V3 POST-HOC round 2 (added after an internal independent review; exploratory, NOT pre-registered). All operating points selected on DEV.
  1. Probabilistic-logic baseline (weighted model counting): P(f) under independent calibrated leaf probabilities p(c|I) -- the SAME evidence as
     GROUND-ONTO V3 -- computed exactly by Shannon expansion on repeated variables. External (unobservable) names are free: lower/upper bounds
     over their assignments. Bool-V3 forced: YES iff P > t. PartialMix three-state: YES iff P_min > a, NO iff P_max <= b, else UNKNOWN.
  2. Acquisition baselines on Bool-V3 TEST with image-independent priors (DEV prevalence): expected-information-gain greedy (EIG about the value of
     f under independent priors, WMC) and prior-uncertainty order; same exact stopping rule as every other strategy.
  3. Proof-guided acquisition on PartialMix TEST: how often the differing variable is only an external name (fallback to prevalence order).
Writes GROUND_V3/results/TABLE_DATA/v3_posthoc2.json."""
import json, math, random, collections
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; src = open(V3 + "/code/evaluation/v3_heldout.py").read()
G = {"__name__": "v3_posthoc2"}; exec(src[:src.index("# ======================= HV3-1")].replace('json.dump(OUT', '(lambda *a, **k: None)(OUT'), G)
from ground_onto.decide import concept_formula, eval3, _miss_leaf
from ground_onto.exact_sat import exact_value
from ground_onto.semantics import T, F, U
qt, qd, bt, bd, CPM, REF, p, LEAVES, GOLD = G["qt"], G["qd"], G["bt"], G["bd"], G["CPM"], G["REF"], G["p"], G["LEAVES"], G["GOLD"]
metrics, pboot, gb = G["metrics"], G["pboot"], G["gb"]; OUT = {"status": "post-hoc round 2 (after internal review); exploratory"}
def occ(f, acc):
    k = next(iter(f))
    if k == "leaf": acc[f["leaf"]] += 1
    elif k == "not": occ(f["not"], acc)
    else: [occ(x, acc) for x in f[k]]
    return acc
def tree_p(f, pr, fix):
    k = next(iter(f))
    if k == "leaf": c = f["leaf"]; return (1.0 if fix[c] else 0.0) if c in fix else pr[c]
    if k == "not": return 1.0 - tree_p(f["not"], pr, fix)
    ps = [tree_p(x, pr, fix) for x in f[k]]
    return float(np.prod(ps)) if k == "and" else 1.0 - float(np.prod([1 - x for x in ps]))
def wmc(f, pr, fix=None):
    fix = dict(fix or {}); rep = [c for c, n in occ(f, collections.Counter()).items() if n > 1 and c not in fix]
    if not rep: return tree_p(f, pr, fix)
    c = rep[0]; return pr[c] * wmc(f, pr, {**fix, c: True}) + (1 - pr[c]) * wmc(f, pr, {**fix, c: False})
def bounds(f, pr):
    g = _miss_leaf(f); ext = sorted({c for c in occ(g, collections.Counter()) if c.startswith("?")})
    vals = [wmc(g, pr, dict(zip(ext, a))) for a in (np.array(np.meshgrid(*[[True, False]] * len(ext))).T.reshape(-1, len(ext)).tolist() if ext else [[]])]
    return min(vals), max(vals)
PRI = lambda i: {c: p(i, c) for c in LEAVES}
# 1a. Bool-V3 forced
Pd = [wmc(REF[q["category"]], PRI(q["image_id"])) for q in bd]; Pt = np.array([wmc(REF[q["category"]], PRI(q["image_id"])) for q in bt])
cand = sorted(set(np.quantile(Pd, np.linspace(0.02, 0.98, 97)).round(4)) | {0.5})
tb_ = max(cand, key=lambda t: (np.mean([(x > t) == q["gold"] for x, q in zip(Pd, bd)]), -abs(t - 0.5)))
pw = Pt > tb_; cv3 = (G["pv3"] == gb).astype(float)
OUT["BoolV3_WMC"] = {"t": float(tb_), "acc": 100 * float(np.mean(pw == gb)), "vs_v3": pboot(cv3 - (pw == gb).astype(float), [q["image_id"] for q in bt], [q["category"] for q in bt])}
# 1b. PartialMix three-state
Bd = [bounds(concept_formula(CPM, q["category"]), PRI(q["image_id"])) for q in qd]; Bt = [bounds(concept_formula(CPM, q["category"]), PRI(q["image_id"])) for q in qt]
def three(B, a, b): return ["YES" if lo > a else "NO" if hi <= b else "UNKNOWN" for lo, hi in B]
qs_ = sorted(set(np.quantile([x for lo, hi in Bd for x in (lo, hi)], np.linspace(0.02, 0.98, 49)).round(4)) | {0.5})
best = max(((a, b) for a in qs_ for b in qs_ if b <= a), key=lambda ab: (np.mean([x == q["gold3"] for x, q in zip(three(Bd, *ab), qd)]), -abs(ab[0] - 0.5) - abs(ab[1] - 0.5)))
pw3 = three(Bt, *best); ref = np.array([a == q["gold3"] for a, q in zip(G["pm_v3"], qt)], float)
OUT["PartialMix_WMC"] = {"a_b": [float(best[0]), float(best[1])], **metrics(pw3, qt),
                         "vs_v3": pboot(ref - np.array([a == q["gold3"] for a, q in zip(pw3, qt)], float), [q["image_id"] for q in qt], [q["category"] for q in qt])}
fixed = three(Bt, 0.5, 0.5); OUT["PartialMix_WMC_fixed_0.5"] = metrics(fixed, qt)
print("WMC", OUT["BoolV3_WMC"]["acc"], OUT["PartialMix_WMC"]["acc3"], OUT["PartialMix_WMC_fixed_0.5"]["acc3"], flush=True)
# 2. acquisition baselines (Bool-V3 TEST)
PREV = {c: float(np.mean([c in GOLD[i] for i in G["devimgs"]])) for c in LEAVES}; blo, bhi = G["blo"], G["bhi"]
def lv(f, acc=None):
    acc = [] if acc is None else acc; k = next(iter(f))
    if k == "leaf":
        if f["leaf"] not in acc: acc.append(f["leaf"])
    elif k == "not": lv(f["not"], acc)
    elif k in ("and", "or"): [lv(x, acc) for x in f[k]]
    return acc
H2 = lambda x: 0.0 if x <= 0 or x >= 1 else -(x * math.log2(x) + (1 - x) * math.log2(1 - x))
def acquire(f, full, strat, fallback_count=None):
    L = lv(f); g = _miss_leaf(f); acq = {}; n = 0; st = lambda: {c: acq.get(c, U) for c in L}; v = eval3(f, st(), "exact")
    while v == U and len(acq) < len(L):
        rest = [c for c in L if c not in acq]
        if strat == "eig":
            fix = {c: (d == T) for c, d in acq.items() if d != U}; pf = wmc(g, {**PREV, **{c: 0.5 for c in occ(g, collections.Counter()) if c.startswith("?")}}, fix)
            def gain(c):
                pr = {**PREV, **{x: 0.5 for x in occ(g, collections.Counter()) if x.startswith("?")}}
                return H2(pf) - (PREV[c] * H2(wmc(g, pr, {**fix, c: True})) + (1 - PREV[c]) * H2(wmc(g, pr, {**fix, c: False})))
            nxt = max(rest, key=lambda c: (round(gain(c), 12), PREV[c]))
        elif strat == "uncertainty": nxt = min(rest, key=lambda c: (abs(PREV[c] - 0.5), -PREV[c]))
        elif strat == "proof":
            _, mt, mf = exact_value(g, st(), want_models=True); diff = [c for c in rest if mt.get(c) != mf.get(c)]
            if not diff and fallback_count is not None: fallback_count[0] += 1
            nxt = max(diff, key=lambda c: PREV[c]) if diff else max(rest, key=lambda c: PREV[c])
        else: nxt = max(rest, key=lambda c: PREV[c])
        acq[nxt] = full[nxt]; n += 1; v = eval3(f, st(), "exact")
    return v, n
AQ = {s: [] for s in ("prevalence", "uncertainty", "eig", "proof")}; agree = collections.Counter()
for q in bt:
    f = REF[q["category"]]; full = G["DEC"](q["image_id"], blo, bhi); rv = eval3(f, full, "exact")
    for s in AQ: v, n = acquire(f, full, s); AQ[s].append(n); agree[s] += v == rv
OUT["acquisition_BoolV3_baselines"] = {s: {"mean_queries": float(np.mean(v)), "agree": f"{agree[s]}/{len(bt)}"} for s, v in AQ.items()}
sav = np.array(AQ["eig"], float) - np.array(AQ["proof"], float); r = pboot(sav / 100.0, [q["image_id"] for q in bt], [q["category"] for q in bt], twoway=False)
OUT["acquisition_BoolV3_baselines"]["proof_vs_eig"] = {"mean_saving": float(sav.mean()), "ci95_images": r["ci95"], "questions_fewer": int((sav > 0).sum()), "questions_more": int((sav < 0).sum())}
print("acq", OUT["acquisition_BoolV3_baselines"], flush=True)
# 3. proof-guided fallback frequency on PartialMix TEST
pmb = G["best"]; fb = [0]; nq = 0; steps = 0; agree_pm = 0
for q in qt:
    f = concept_formula(CPM, q["category"]); full = G["DEC"](q["image_id"], *pmb); rv = eval3(f, full, "exact"); c0 = fb[0]
    v, n = acquire(f, full, "proof", fb); steps += n; nq += fb[0] > c0; agree_pm += v == rv
OUT["PartialMix_proof_fallback"] = {"questions": len(qt), "questions_with_fallback": nq, "fallback_steps": fb[0], "total_queries": steps, "agree": f"{agree_pm}/{len(qt)}"}
print(OUT["PartialMix_proof_fallback"])
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_posthoc2.json", "w"), indent=1, default=float)
