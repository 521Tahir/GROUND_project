"""M3: unify Boolean and three-valued reasoning. On o1-Bool (V1 benchmark; HISTORICAL, its TEST was examined in V1) and on the flat benchmarks:
  fuzzy  = V1 rule: min/max (Goedel) score of calibrated leaf probabilities (A4), one DEV threshold on the score;
  crisp  = V2 rule: leaf decisions delta(c) = T iff p(c) > tau_leaf (complete evidence: no U), then the exact three-valued value (Def. 4),
           tau_leaf chosen on DEV by query accuracy (grid over DEV leaf-probability quantiles).
Reports: accuracy, FPR/FNR, per family, number of question-level disagreements fuzzy vs crisp, sweep over tau_leaf (descriptive), false
positives caused by negation (gold no, prediction yes, and the formula's NEGATED leaves contain a leaf with a false-negative decision),
missing evidence under the SAME crisp semantics (rho of leaves without evidence -> U), and exact equality of sequential vs exhaustive evaluation.
For flat concepts the crisp rule must equal V1's A4 max rule at tau_leaf = tau_A4 (P2): verified numerically on o1/o2/WordNet/Open Images.
Writes GROUND_V2/results/TABLE_DATA/m3_semantics.json."""
import json, os, sys, random, collections
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"
sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula, leaf_decision
from ground_onto.semantics import T, F, U
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
P4 = lambda i, c: prob(CAL2, feat2, i, c)
def fz(f, p):
    k = next(iter(f))
    if k == "leaf": return p(f["leaf"])
    if k == "missing": return 0.0
    if k == "not": return 1 - fz(f["not"], p)
    if k == "and": return min(fz(x, p) for x in f["and"])
    return max(fz(x, p) for x in f["or"])
def neg_leaves(f, pol=True, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf":
        if not pol: acc.add(f["leaf"])
    elif k == "not": neg_leaves(f["not"], not pol, acc)
    elif k in ("and", "or"): [neg_leaves(x, pol, acc) for x in f[k]]
    return acc
OUT = {}
def evaluate(name, onto_path, sfx, scene=True):
    U_ = json.load(open(onto_path)); tbox = {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U_.items()}
    C = Compiler(tbox, LEAVES)
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    F_ = {q: concept_formula(C, q) for q in {x["category"] for x in qd + qt}}
    assert all(C.R[q].status == "ok" for q in F_), "unexpected status"
    probs = lambda i: (lambda c: P4(i, c))
    # fuzzy (V1)
    sfz = lambda q: fz(F_[q["category"]], probs(q["image_id"])); tf = fit_tau([sfz(q) for q in qd], [q["gold"] for q in qd])
    pf = [sfz(q) > tf for q in qt]
    # crisp (V2): choose tau_leaf on DEV
    def crisp(q, tau, miss=frozenset(), seq=False):
        dec = {c: (U if c in miss else leaf_decision(P4(q["image_id"], c), tau)) for c in LEAVES}
        return decide(C, q["category"], dec, sequential=seq)[0]
    grid = sorted(set(np.quantile([P4(i, c) for i in dev_imgs for c in LEAVES], np.linspace(0.80, 0.995, 60)).round(4)))
    dev_acc = {t: np.mean([(crisp(q, t) == "YES") == q["gold"] for q in qd]) for t in grid}
    tl = max(grid, key=lambda t: (dev_acc[t], -abs(t - 0.5)))
    pc = [crisp(q, tl) == "YES" for q in qt]; g = [q["gold"] for q in qt]
    def stats(p):
        return {"acc": 100 * np.mean([a == b for a, b in zip(p, g)]), "fpr": 100 * np.mean([a for a, b in zip(p, g) if not b]), "fnr": 100 * np.mean([not a for a, b in zip(p, g) if b])}
    fams = sorted({q["family"] for q in qt})
    R = {"n_test": len(qt), "tau_fuzzy": tf, "tau_leaf_crisp": tl, "fuzzy": stats(pf), "crisp": stats(pc),
         "disagreements": int(sum(a != b for a, b in zip(pf, pc))), "dis_fuzzy_right": int(sum(a != b and a == y for a, b, y in zip(pf, pc, g))),
         "dis_crisp_right": int(sum(a != b and b == y for a, b, y in zip(pf, pc, g))),
         "by_family": {f: {"n": sum(q["family"] == f for q in qt), "fuzzy": 100 * np.mean([pf[i] == g[i] for i, q in enumerate(qt) if q["family"] == f]),
                           "crisp": 100 * np.mean([pc[i] == g[i] for i, q in enumerate(qt) if q["family"] == f])} for f in fams}}
    # ---- V2 banded three-valued rule: decisions F (p<=lo) / U (lo<p<hi) / T (p>=hi), exact value; binary policy for U chosen on DEV ----
    def banded(q, lo, hi, miss=frozenset()):
        dec = {c: (U if c in miss else (T if P4(q["image_id"], c) >= hi else F if P4(q["image_id"], c) <= lo else U)) for c in LEAVES}
        return decide(C, q["category"], dec)[0]
    from ground_onto.decide import eval_formula
    def kleene_band(q, t):
        dec = {c: (T if P4(q["image_id"], c) >= 1 - t else F if P4(q["image_id"], c) <= t else U) for c in LEAVES}
        return eval_formula(F_[q["category"]], dec)
    R["fuzzy_equals_kleene_band_accept_TU"] = f"{sum((sfz(q) > tf) == (kleene_band(q, tf) in (T, U)) for q in qt)}/{len(qt)}" if tf < 0.5 else "n/a (tau>=0.5)"
    lows = sorted(set(np.quantile([P4(i, c) for i in dev_imgs for c in LEAVES], np.linspace(0.80, 0.99, 25)).round(4)))
    cand = [(lo, hi) for lo in lows for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]   # includes the symmetric band (V1 fuzzy family, P12)
    best = None
    for lo, hi in cand:
        a_d = [banded(q, lo, hi) for q in qd]
        for pol in ("YES", "NO"):
            acc_ = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_d, qd)])
            if best is None or acc_ > best[0] + 1e-12: best = (acc_, lo, hi, pol)
    _, lo, hi, pol = best; ab = [banded(q, lo, hi) for q in qt]; pb = [(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in ab]
    det = [i for i, a in enumerate(ab) if a != "UNKNOWN"]
    R["v2_banded"] = dict(stats(pb), lo=lo, hi=hi, u_policy=pol, coverage_determinate=100 * len(det) / len(qt),
                          acc_determinate=100 * np.mean([(ab[i] == "YES") == g[i] for i in det]),
                          by_family={f: 100 * np.mean([pb[i] == g[i] for i, q in enumerate(qt) if q["family"] == f]) for f in fams})
    mcb = {}
    for rho in (0.0, 0.1, 0.2, 0.3):
        cov, acc_d, fno, fyes = [], [], [], []
        for j in range(10 if rho else 1):
            miss = frozenset(random.Random(f"m3|{rho}|{j}").sample(LEAVES, round(rho * 80))); ans = [banded(q, lo, hi, miss) for q in qt]
            d_ = [i for i, a in enumerate(ans) if a != "UNKNOWN"]; cov.append(100 * len(d_) / len(qt))
            acc_d.append(100 * np.mean([(ans[i] == "YES") == g[i] for i in d_]) if d_ else float("nan"))
            fno.append(100 * np.mean([a == "NO" and y for a, y in zip(ans, g)])); fyes.append(100 * np.mean([a == "YES" and not y for a, y in zip(ans, g)]))
        mcb[str(rho)] = {"coverage": float(np.mean(cov)), "acc_determinate": float(np.nanmean(acc_d)), "false_no": float(np.mean(fno)), "false_yes": float(np.mean(fyes))}
    R["v2_banded"]["missing_same_semantics"] = mcb
    # threshold sweep (descriptive, TEST)
    R["sweep"] = {str(t): 100 * np.mean([(crisp(q, t) == "YES") == y for q, y in zip(qt, g)]) for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)}
    # false positives through negation
    fpneg = 0
    for q, p, y in zip(qt, pc, g):
        if p and not y:
            nl = neg_leaves(F_[q["category"]])
            if any(z in GOLD[q["image_id"]] and P4(q["image_id"], z) <= tl for z in nl): fpneg += 1
    R["fp_total"] = int(sum(p and not y for p, y in zip(pc, g))); R["fp_caused_by_negated_false_negative"] = fpneg
    # missing evidence under the same semantics
    mc = {}
    for rho in (0.0, 0.1, 0.2, 0.3):
        acc_ans, cov, unj_no, unj_yes = [], [], [], []
        for j in range(10 if rho else 1):
            miss = frozenset(random.Random(f"m3|{rho}|{j}").sample(LEAVES, round(rho * 80)))
            ans = [crisp(q, tl, miss) for q in qt]; answered = [i for i, a in enumerate(ans) if a in ("YES", "NO")]
            cov.append(100 * len(answered) / len(qt)); acc_ans.append(100 * np.mean([(ans[i] == "YES") == g[i] for i in answered]) if answered else float("nan"))
            unj_no.append(100 * np.mean([a == "NO" and y for a, y in zip(ans, g)])); unj_yes.append(100 * np.mean([a == "YES" and not y for a, y in zip(ans, g)]))
        mc[str(rho)] = {"coverage": float(np.mean(cov)), "acc_answered": float(np.nanmean(acc_ans)), "false_no": float(np.mean(unj_no)), "false_yes": float(np.mean(unj_yes))}
    R["missing_same_semantics"] = mc
    # sequential == exhaustive on real data (with and without missing evidence)
    miss = frozenset(random.Random("m3seq").sample(LEAVES, 16)); eq = 0
    for q in qt: eq += crisp(q, tl, miss, seq=True) == crisp(q, tl, miss, seq=False)
    R["sequential_equals_exhaustive"] = f"{eq}/{len(qt)}"
    OUT[name] = R
    print(name, {k: v for k, v in R.items() if k not in ("by_family", "sweep", "missing_same_semantics")})
evaluate("o1-Bool", f"{O}/user_ontology_bool.json", "_bool")
# flat benchmarks: crisp at tau_A4 must equal A4 exactly (P2)
AG = json.load(open(V1 + "/results/TABLE_DATA/aggregation.json")); flat = {}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages")):
    U_ = json.load(open(f"{O}/user_ontology{sfx}.json")); C = Compiler({k: {"rules": v["rules"]} for k, v in U_.items()}, LEAVES)
    t4 = AG[name]["A4 max two-source p"]["tau"]; qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    same = sum((decide(C, q["category"], {c: leaf_decision(P4(q["image_id"], c), t4) for c in LEAVES})[0] == "YES") ==
               (max(P4(q["image_id"], c) for c in U_[q["category"]]["members"]) > t4) for q in qt)
    flat[name] = {"identical_to_A4": f"{same}/{len(qt)}", "compiled_equals_v1_members": all(set(C.R[k].leaves) == set(v["members"]) for k, v in U_.items())}
OUT["flat_equivalence"] = flat; print(flat)
json.dump(OUT, open(V2 + "/results/TABLE_DATA/m3_semantics.json", "w"), indent=1)
