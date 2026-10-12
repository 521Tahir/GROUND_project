"""W6 boundary tests for the supported fragment F. Part S (symbolic) checks the reference compiler; part E (empirical) uses cached TEST leaf
evidence (no new model calls) with the DEV-fitted thresholds stored in aggregation.json (o1 entry). Nothing here is tuned on TEST:
the stress tests take the DEV operating point as fixed and only measure what happens.

S1 reproduction: the reference compiler reproduces the stored member lists of every benchmark ontology (o1, o2, WordNet, OpenImages, renamed).
S2 deep nesting: chains of user concepts of depth 1..200 compile to the same leaves as the flat union (P1).
S3 overlap / repetition: repeated operands and overlapping sub-definitions give the set union (idempotence).
S4 renaming invariance (P3): 1,000 random bijections on user names leave every compiled leaf set unchanged.
S5 edits: add/remove semantics incl. removal of a non-member (no-op, noted).
S6 invalid inputs: cycles, contradictory add+remove, edit operand outside V, unsupported rule type -> 'invalid', never an answer.
S7 unknown concepts: an operand that is neither a leaf nor defined -> 'partial'; decide() returns yes only when a known leaf is positive,
   otherwise 'unknown' (never a silent no).
E1 large unions: random unions of k in {1,2,4,8,16,32,64,80} leaves on the 300 TEST images (20 random sets per k, gold = exhaustive COCO
   presence); accuracy / FPR / FNR of A0 (max fused score) and A4 (DEV-calibrated two-source) at their fixed DEV thresholds.
E2 missing coverage: a random fraction rho of the 80 leaves is declared ungroundable (no evidence). Closed-world policy (missing = absent)
   vs three-valued policy (decide()). Reports coverage, accuracy on answered questions and the unjustified-negative rate
   (answered 'no' while y_T = 1) on the o1 TEST questions; 20 random draws per rho. Comparison: a confidence-based abstainer that answers the
   same NUMBER of questions (the most confident ones under the closed-world score).
E3 incorrect visual evidence: for a random fraction eps of (image, leaf) pairs the MLLM evidence is replaced by a value sampled from the DEV
   score distribution of the opposite class (random label-flip noise on the MLLM source only; the detector source is left clean); A0 (single source) vs A4 (two-source) on o1 TEST; 10 draws per eps.
E4 incomplete evidence: the detector source is unavailable (A4 falls back to the DEV-calibrated MLLM-only A1 at its own DEV threshold).
Writes results/TABLE_DATA/difficult_cases.json."""
import json, random, time, itertools, collections, sys
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; sys.path.insert(0, V1 + "/code")
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
from v1_fragment_compiler import compile_tbox, decide, CompileResult
AG = json.load(open(V1 + "/results/TABLE_DATA/aggregation.json"))["o1"]
T0, T1, T4 = AG["A0 max score (original)"]["tau"], AG["A1 max calibrated p"]["tau"], AG["A4 max two-source p"]["tau"]
OUT = {"thresholds_from_DEV": {"A0": T0, "A1": T1, "A4": T4}}
V = set(LEAVES)
# ---------------- S: symbolic ----------------
S = {}
ok = {}
for sfx in ("", "_o2", "_wn", "_oi", "_lex", "_o2_lex", "_neu", "_o2_neu"):
    try: U = json.load(open(f"{O}/user_ontology{sfx}.json"))
    except FileNotFoundError: continue
    R = compile_tbox({k: {"rules": v["rules"]} for k, v in U.items()}, V)
    ok[sfx or "o1"] = {"n": len(U), "exact": sum(R[k].status == "ok" and set(R[k].leaves) == set(U[k]["members"]) for k in U)}
S["S1_reproduction"] = ok
t = time.time(); rows = []
for d in (1, 2, 5, 10, 50, 200):
    base = random.Random(d).sample(LEAVES, 6); T = {"n0": {"rules": [{"type": "union", "of": base[:2]}]}}
    for j in range(1, d + 1): T[f"n{j}"] = {"rules": [{"type": "union", "of": [f"n{j-1}", base[2 + j % 4]]}]}
    r = compile_tbox(T, V)[f"n{d}"]; rows.append({"depth": d, "status": r.status, "equals_flat_union": set(r.leaves) == set(base[:2]) | {base[2 + j % 4] for j in range(1, d + 1)}})
S["S2_deep_nesting"] = rows
T = {"a": {"rules": [{"type": "union", "of": ["dog", "cat", "dog"]}]}, "b": {"rules": [{"type": "union", "of": ["cat", "horse"]}]},
     "c": {"rules": [{"type": "union", "of": ["a", "b", "a", "cat"]}]}}
r = compile_tbox(T, V); S["S3_overlap_repetition"] = {"a": sorted(r["a"].leaves), "c": sorted(r["c"].leaves), "pass": set(r["c"].leaves) == {"dog", "cat", "horse"}}
U = json.load(open(f"{O}/user_ontology.json")); TU = {k: {"rules": v["rules"]} for k, v in U.items()}; R0 = compile_tbox(TU, V); inv = 0
for s in range(1000):
    names = list(TU); perm = names[:]; random.Random(s).shuffle(perm); pi = {a: f"zz{b}{s}" for a, b in zip(names, perm)}
    Tp = {pi[k]: {"rules": [dict(r, of=[pi.get(o, o) for o in r["of"]]) for r in v["rules"]]} for k, v in TU.items()}
    Rp = compile_tbox(Tp, V); inv += all(Rp[pi[k]].leaves == R0[k].leaves for k in TU)
S["S4_renaming_invariance"] = {"bijections": 1000, "all_identical": inv}
T = {"pet": {"rules": [{"type": "union", "of": ["dog", "cat", "bird"]}, {"type": "remove", "of": ["bird", "zebra"]}, {"type": "add", "of": ["teddy bear"]}]}}
r = compile_tbox(T, V)["pet"]; S["S5_edits"] = {"leaves": sorted(r.leaves), "notes": r.notes, "pass": set(r.leaves) == {"dog", "cat", "teddy bear"}}
inval = {"cycle": {"x": {"rules": [{"type": "union", "of": ["y", "dog"]}]}, "y": {"rules": [{"type": "union", "of": ["x"]}]}},
         "contradictory_edit": {"x": {"rules": [{"type": "union", "of": ["dog"]}, {"type": "add", "of": ["cat"]}, {"type": "remove", "of": ["cat"]}]}},
         "edit_outside_V": {"x": {"rules": [{"type": "union", "of": ["dog"]}, {"type": "add", "of": ["unicorn"]}]}},
         "unsupported_negation": {"x": {"rules": [{"type": "union", "of": ["dog"]}, {"type": "not", "of": ["cat"]}]}},
         "inherits_invalid": {"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "union", "of": ["dog"]}, {"type": "add", "of": ["cat"]}, {"type": "remove", "of": ["cat"]}]}}}
S["S6_invalid"] = {k: {q: (compile_tbox(T, V)[q].status, compile_tbox(T, V)[q].reason) for q in T} for k, T in inval.items()}
T = {"x": {"rules": [{"type": "union", "of": ["dog", "wolf"]}]}, "y": {"rules": [{"type": "union", "of": ["x", "cat"]}]}}
R = compile_tbox(T, V)
S["S7_unknown_concept"] = {"x": [R["x"].status, sorted(R["x"].missing)], "y": [R["y"].status, sorted(R["y"].missing)],
                           "decide(dog=1)": decide(R["y"], {"dog": 1, "cat": 0}), "decide(dog=0,cat=0)": decide(R["y"], {"dog": 0, "cat": 0}),
                           "decide_complete_ok(dog=0,cat=0)": decide(compile_tbox({"z": {"rules": [{"type": "union", "of": ["dog", "cat"]}]}}, V)["z"], {"dog": 0, "cat": 0})}
OUT["symbolic"] = S
# ---------------- E: empirical on cached TEST evidence ----------------
def P4(i, c): return prob(CAL2, feat2, i, c)
def P1(i, c): return prob(CAL1, feat1, i, c)
SC0 = {(i, c): s_f(i, c) for i in test_imgs for c in LEAVES}; SC4 = {(i, c): P4(i, c) for i in test_imgs for c in LEAVES}
SC1 = {(i, c): P1(i, c) for i in test_imgs for c in LEAVES}
E1 = {}
for k in (1, 2, 4, 8, 16, 32, 64, 80):
    st_ = {"A0": [0, 0, 0, 0], "A4": [0, 0, 0, 0]}   # tp fp tn fn
    for j in range(20):
        Ls = random.Random(f"E1|{k}|{j}").sample(LEAVES, k)
        for i in test_imgs:
            g = any(c in GOLD[i] for c in Ls)
            for nm, sc, t in (("A0", SC0, T0), ("A4", SC4, T4)):
                y = max(sc[(i, c)] for c in Ls) > t; st_[nm][0 if (y and g) else 1 if (y and not g) else 2 if not g else 3] += 1
    E1[k] = {nm: {"acc": 100 * (v[0] + v[2]) / sum(v), "fpr": 100 * v[1] / max(1, v[1] + v[2]), "fnr": 100 * v[3] / max(1, v[0] + v[3]),
                  "pos_rate": 100 * (v[0] + v[3]) / sum(v), "n": sum(v)} for nm, v in st_.items()}
OUT["E1_large_unions"] = E1
qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user.jsonl")) if q["image_id"] in LF]
RU = compile_tbox(TU, V)
E2 = {}
for rho in (0.0, 0.05, 0.1, 0.2, 0.3):
    agg = collections.defaultdict(list)
    for j in range(20 if rho else 1):
        miss = set(random.Random(f"E2|{rho}|{j}").sample(LEAVES, round(rho * 80)))
        cw = [0, 0, 0]; tv = [0, 0, 0, 0]; conf_rows = []   # closed-world: correct, unjustified-no, n ; three-valued: answered, correct, unjustified-no, unknown
        for q in qt:
            i = q["image_id"]; Ls = RU[q["category"]].leaves; g = q["gold"]
            ld = {c: (None if c in miss else int(SC4[(i, c)] > T4)) for c in Ls}
            y_cw = any(v == 1 for v in ld.values()); cw[0] += (y_cw == g); cw[1] += (not y_cw and g); cw[2] += 1
            a = decide(CompileResult("ok", Ls), ld)
            sc_cw = max((SC4[(i, c)] for c in Ls if c not in miss), default=0.0); conf_rows.append((abs(sc_cw - T4), (sc_cw > T4) == g, (sc_cw <= T4) and g))
            if a == "unknown": tv[3] += 1; continue
            tv[0] += 1; tv[1] += ((a == "yes") == g); tv[2] += (a == "no" and g)
        agg["cw_acc"].append(100 * cw[0] / cw[2]); agg["cw_unjustified_no"].append(100 * cw[1] / cw[2])
        agg["tv_coverage"].append(100 * tv[0] / cw[2]); agg["tv_acc_answered"].append(100 * tv[1] / max(1, tv[0]))
        agg["tv_unjustified_no"].append(100 * tv[2] / cw[2]); agg["tv_unknown"].append(100 * tv[3] / cw[2])
        # confidence-based abstainer at MATCHED coverage (answers the tv[0] most confident questions of the closed-world rule)
        keep = sorted(conf_rows, key=lambda r: -r[0])[:tv[0]]
        agg["conf_acc_answered"].append(100 * np.mean([r[1] for r in keep]) if keep else float("nan")); agg["conf_unjustified_no"].append(100 * sum(r[2] for r in keep) / cw[2])
    E2[rho] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in agg.items()}
OUT["E2_missing_coverage"] = E2
devsc = {c: ([s_f(i, c) for i in dev_imgs if c in GOLD[i]], [s_f(i, c) for i in dev_imgs if c not in GOLD[i]]) for c in LEAVES}
pos_all = [x for c in LEAVES for x in devsc[c][0]]; neg_all = [x for c in LEAVES for x in devsc[c][1]]
E3 = {}
for eps in (0.0, 0.02, 0.05, 0.1, 0.2):
    accs = {"A0": [], "A4": []}
    for j in range(10 if eps else 1):
        rr = random.Random(f"E3|{eps}|{j}"); bad = {}
        for i in test_imgs:
            for c in LEAVES:
                if rr.random() < eps: bad[(i, c)] = rr.choice(neg_all if c in GOLD[i] else pos_all)
        def s0(i, c): return bad.get((i, c), SC0[(i, c)])
        def s4(i, c):
            if (i, c) not in bad: return SC4[(i, c)]
            w = CAL2[c]; x = np.array([bad[(i, c)], OW[i].get(c, 0.0), 1.0])
            z = (x @ w) if not isinstance(w, tuple) else (np.array([x @ w[1], 1.0]) @ w[2]); return float(1 / (1 + np.exp(-z)))
        for nm, f, t in (("A0", s0, T0), ("A4", s4, T4)):
            accs[nm].append(100 * sum((max(f(q["image_id"], c) for c in RU[q["category"]].leaves) > t) == q["gold"] for q in qt) / len(qt))
    E3[eps] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in accs.items()}
OUT["E3_incorrect_evidence"] = E3
OUT["E4_detector_unavailable"] = {nm: 100 * sum((max(sc[(q["image_id"], c)] for c in RU[q["category"]].leaves) > t) == q["gold"] for q in qt) / len(qt)
                                  for nm, sc, t in (("A4_two_source", SC4, T4), ("A1_mllm_only_fallback", SC1, T1), ("A0_original", SC0, T0))}
json.dump(OUT, open(V1 + "/results/TABLE_DATA/difficult_cases.json", "w"), indent=1, default=str)
print(json.dumps(OUT["symbolic"], indent=0, default=str)[:3000])
for k, v in E1.items(): print("E1 k", k, {n: (round(x["acc"], 1), round(x["fpr"], 1), round(x["fnr"], 1)) for n, x in v.items()})
for k, v in E2.items(): print("E2 rho", k, {n: round(x[0], 1) for n, x in v.items()})
for k, v in E3.items(): print("E3 eps", k, {n: round(x[0], 1) for n, x in v.items()})
print("E4", OUT["E4_detector_unavailable"])
