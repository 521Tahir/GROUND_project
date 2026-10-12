"""GROUND-ONTO V1 aggregation study (W2/W6/W7). All calibration on DEV images only; TEST used once for reporting.
Evidence (cached, no new model calls): per-leaf fused GROUND score s (checkpoint gx23_s0), plain Qwen2.5-VL margin m, OWLv2 box score d.
Leaf-level supervision: exhaustive COCO presence of each of the 80 leaves on the 150 DEV images (12,000 labelled leaf instances).
Variants (query Q with compiled leaves L(Q), |L(Q)| = k):
  A0  max_c s(c)            > tau                        (original GROUND-ONTO)
  A1  max_c p(c)            > tau,  p(c) = sigmoid(w_c s + b_c), per-leaf Platt scaling with a pooled prior (shrinkage)
  A2  1 - prod_c (1 - p(c)) > tau                        (noisy-OR under conditional independence)
  A3  max_c s(c)            > tau0 + beta * log k         (set-size-aware threshold)
  A4  max_c p2(c)           > tau,  p2 = logistic(s, d)   (two-source leaf evidence: MLLM + detector, per-leaf pooled logistic)
  A5  A4 with abstention: yes if P > t_hi, no if P < t_lo, else UNKNOWN (risk-coverage over DEV-chosen operating points)
Adaptive verification (cost): leaves visited in decreasing DEV prior prevalence; stop at the first leaf with p(c) > tau_pos (certified positive);
answer 'no' only after all k leaves are below tau_pos. Reports leaves evaluated per query vs exhaustive k and the accuracy of the sequential rule.
Writes GROUND_V1/results/TABLE_DATA/aggregation.json and prints a summary."""
import json, os, math, random, collections, zipfile, statistics as st
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
D = os.environ.get("GROUND_DATA", "/ceph_data/tahirahmad/GROUND_v2/data")
FUS_A, FUS_B, FUS_C = 0.7005, 0.8221, 1.1399
LF = {json.loads(l)["image_id"]: json.loads(l) for l in open(f"{O}/leafscores_fast_gx23_s0.jsonl")}
PQ = {json.loads(l)["image_id"]: json.loads(l)["m"] for l in open(f"{O}/gen_qwen2_5_vl_7b_leaves.jsonl")}
OW = {json.loads(l)["image_id"]: json.loads(l)["s"] for l in open(f"{O}/owl_scores.jsonl")}
LEAVES = sorted(next(iter(LF.values()))["m"])
def s_f(i, c): r = LF[i]; return FUS_A * r["m"][c] + FUS_B * (r["e_hat"].get(c) or 0.0) + FUS_C
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; GOLD = collections.defaultdict(set)
for a in inst["annotations"]: GOLD[a["image_id"]].add(cn[a["category_id"]])
dev_imgs = sorted({r["image_id"] for r in LF.values() if r["split"] == "dev"}); test_imgs = sorted({r["image_id"] for r in LF.values() if r["split"] == "test"})
# ---------------- leaf-level calibration on DEV ----------------
def fit_logistic(X, y, l2=1.0, iters=300):
    X = np.asarray(X, float); y = np.asarray(y, float); w = np.zeros(X.shape[1])
    for _ in range(iters):                       # Newton / IRLS with L2
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) + l2 * np.r_[w[:-1], 0]
        Hm = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[np.ones(len(w) - 1), 0]) + 1e-6 * np.eye(len(w))
        w -= np.linalg.solve(Hm, g)
    return w
feat1 = lambda i, c: [s_f(i, c), 1.0]
feat2 = lambda i, c: [s_f(i, c), OW[i].get(c, 0.0), 1.0]
pooled1 = fit_logistic([feat1(i, c) for i in dev_imgs for c in LEAVES], [c in GOLD[i] for i in dev_imgs for c in LEAVES])
pooled2 = fit_logistic([feat2(i, c) for i in dev_imgs if i in OW for c in LEAVES], [c in GOLD[i] for i in dev_imgs if i in OW for c in LEAVES])
def per_leaf(feat, pooled):
    W_ = {}
    for c in LEAVES:
        X = [feat(i, c) for i in dev_imgs if i in OW]; y = [c in GOLD[i] for i in dev_imgs if i in OW]
        if sum(y) < 3: W_[c] = pooled; continue  # too few DEV positives: use the pooled model
        # shrinkage toward the pooled model: fit offset on top of pooled logit
        base = np.asarray(X) @ pooled; Xo = np.c_[base, np.ones(len(base))]; wo = fit_logistic(Xo, y, l2=5.0)
        W_[c] = ("offset", pooled, wo)
    return W_
CAL1 = per_leaf(feat1, pooled1); CAL2 = per_leaf(feat2, pooled2)
def prob(CAL, feat, i, c):
    w = CAL[c]; x = np.asarray(feat(i, c))
    z = (x @ w) if not isinstance(w, tuple) else (np.array([x @ w[1], 1.0]) @ w[2])
    return float(1 / (1 + math.exp(-z)))
def leaf_ece(CAL, feat, imgs):
    P = [(prob(CAL, feat, i, c), c in GOLD[i]) for i in imgs for c in LEAVES]; bins = collections.defaultdict(list)
    for p, y in P: bins[min(int(p * 10), 9)].append((p, y))
    return sum(len(b) / len(P) * abs(st.mean(p for p, _ in b) - st.mean(y for _, y in b)) for b in bins.values())
# empirical dependence of leaf false positives (W2 8.3): correlation of FP indicators within an image at the DEV threshold of A0
# ---------------- query-level evaluation ----------------
def acc(pred, gold): return 100 * sum(p == g for p, g in zip(pred, gold)) / len(gold)
def fit_tau(scores, gold):
    c = sorted(set(round(x, 4) for x in scores)); P = sorted(zip(scores, gold)); n = len(P); npos = sum(gold); bt, ba, i, nl, pl = None, -1, 0, 0, 0
    for t in c:
        while i < n and P[i][0] <= t: pl += P[i][1]; nl += (not P[i][1]); i += 1
        if nl + npos - pl > ba: ba, bt = nl + npos - pl, t
    return bt
RES = {}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages")):
    if not os.path.exists(f"{O}/user_ontology{sfx}.json"): continue
    U = json.load(open(f"{O}/user_ontology{sfx}.json"))
    qd = [json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")]; qt = [json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")]
    qd = [q for q in qd if q["image_id"] in LF and q["image_id"] in OW]; qt = [q for q in qt if q["image_id"] in LF and q["image_id"] in OW]
    mem = lambda q: U[q["category"]]["members"]
    S = {"A0 max score (original)": lambda q: max(s_f(q["image_id"], c) for c in mem(q)),
         "A1 max calibrated p": lambda q: max(prob(CAL1, feat1, q["image_id"], c) for c in mem(q)),
         "A2 noisy-OR calibrated": lambda q: 1 - math.prod(1 - prob(CAL1, feat1, q["image_id"], c) for c in mem(q)),
         "A4 max two-source p": lambda q: max(prob(CAL2, feat2, q["image_id"], c) for c in mem(q)),
         "plain-Qwen max margin": lambda q: max(PQ[q["image_id"]][c] for c in mem(q)) if q["image_id"] in PQ else -99.0}
    # the strongest baseline (B2-32B-CoT compiled lists) receives exactly the same evidence variants (fairness)
    if os.path.exists(f"{O}/llm_compiled{sfx}_32b_cot.json"):
        LC = json.load(open(f"{O}/llm_compiled{sfx}_32b_cot.json")); lm = lambda q: (LC.get(f"user:{q['category']}", {}).get("members") or [])
        S["B2-32B-CoT + A0 evidence"] = lambda q: max((s_f(q["image_id"], c) for c in lm(q)), default=-99.0)
        S["B2-32B-CoT + A1 evidence"] = lambda q: max((prob(CAL1, feat1, q["image_id"], c) for c in lm(q)), default=0.0)
        S["B2-32B-CoT + A4 evidence"] = lambda q: max((prob(CAL2, feat2, q["image_id"], c) for c in lm(q)), default=0.0)
    R = {}
    for nm, f in S.items():
        sd = [f(q) for q in qd]; gd = [q["gold"] for q in qd]; t = fit_tau(sd, gd); pt = [f(q) > t for q in qt]; g = [q["gold"] for q in qt]
        R[nm] = {"acc": acc(pt, g), "dev_acc": acc([x > t for x in sd], gd), "tau": t, "_pred": pt}
    # A3 set-size-aware threshold: grid over beta on DEV, tau0 refit for each beta
    best = None
    for beta in np.linspace(-1.0, 1.0, 41):
        sd = [S["A0 max score (original)"](q) - beta * math.log(len(mem(q))) for q in qd]; t = fit_tau(sd, [q["gold"] for q in qd])
        a_ = acc([x > t for x in sd], [q["gold"] for q in qd])
        if best is None or a_ > best[0] + 1e-9: best = (a_, beta, t)
    _, beta, t = best; pt = [S["A0 max score (original)"](q) - beta * math.log(len(mem(q))) > t for q in qt]
    R["A3 set-size-aware threshold"] = {"acc": acc(pt, [q["gold"] for q in qt]), "dev_acc": best[0], "beta": float(beta), "tau": t, "_pred": pt}
    # per set-size accuracy and false-positive rates (W2 8.3)
    g = [q["gold"] for q in qt]; ks = [len(mem(q)) for q in qt]
    bins = [(1, 3), (4, 7), (8, 15), (16, 99)]
    for nm in list(R):
        R[nm]["by_k"] = {f"{lo}-{hi}": {"acc": acc([R[nm]["_pred"][i] for i in range(len(qt)) if lo <= ks[i] <= hi], [g[i] for i in range(len(qt)) if lo <= ks[i] <= hi]) if any(lo <= k <= hi for k in ks) else None,
                                         "fpr": (100 * sum(R[nm]["_pred"][i] and not g[i] for i in range(len(qt)) if lo <= ks[i] <= hi) / max(1, sum((not g[i]) for i in range(len(qt)) if lo <= ks[i] <= hi))),
                                         "n": sum(lo <= k <= hi for k in ks)} for lo, hi in bins}
        conf = [i for i, q in enumerate(qt) if q.get("conflict")]
        R[nm]["conflict"] = acc([R[nm]["_pred"][i] for i in conf], [g[i] for i in conf]) if conf else None
    # A5 abstention on A4 probabilities: risk-coverage on TEST at DEV-chosen symmetric bands
    P_d = [S["A4 max two-source p"](q) for q in qd]; P_t = [S["A4 max two-source p"](q) for q in qt]; t4 = R["A4 max two-source p"]["tau"]
    rc = []
    for width in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
        lo, hi = max(0, t4 - width), min(1, t4 + width)
        ans = [(p > hi, True) if (p > hi or p < lo) else (None, False) for p in P_t]
        cov = [i for i, (a_, ok) in enumerate(ans) if ok]
        rc.append({"band": width, "coverage": 100 * len(cov) / len(qt), "risk": 100 - (acc([ans[i][0] for i in cov], [g[i] for i in cov]) if cov else 100.0)})
    R["A5 abstention (risk-coverage)"] = {"curve": rc}
    # adaptive verification: prevalence-ordered sequential evaluation with certified-positive stopping (A1 probabilities, DEV threshold)
    prev = {c: st.mean(c in GOLD[i] for i in dev_imgs) for c in LEAVES}; tpos = R["A1 max calibrated p"]["tau"]
    visited, preds = [], []
    for q in qt:
        order = sorted(mem(q), key=lambda c: -prev[c]); n_ = 0; yes = False
        for c in order:
            n_ += 1
            if prob(CAL1, feat1, q["image_id"], c) > tpos: yes = True; break
        visited.append(n_); preds.append(yes)
    R["Adaptive verification (A1, certified-positive stop)"] = {"acc": acc(preds, g), "mean_leaves_visited": st.mean(visited), "mean_leaves_exhaustive": st.mean(ks),
                                                                "identical_to_A1": all(a_ == b_ for a_, b_ in zip(preds, R["A1 max calibrated p"]["_pred"]))}
    t4p = R["A4 max two-source p"]["tau"]; visited4, preds4 = [], []          # same policy with the deployed V1 (A4) probabilities
    for q in qt:
        n_ = 0; yes = False
        for c in sorted(mem(q), key=lambda c: -prev[c]):
            n_ += 1
            if prob(CAL2, feat2, q["image_id"], c) > t4p: yes = True; break
        visited4.append(n_); preds4.append(yes)
    R["Adaptive verification (A4, certified-positive stop)"] = {"acc": acc(preds4, g), "mean_leaves_visited": st.mean(visited4), "mean_leaves_exhaustive": st.mean(ks),
                                                                "identical_to_A4": all(a_ == b_ for a_, b_ in zip(preds4, R["A4 max two-source p"]["_pred"]))}
    RES[name] = {k: {kk: vv for kk, vv in v.items() if kk != "_pred"} for k, v in R.items()}
    RES[name]["_n_test"] = len(qt)
    # paired predictions for later statistics
    json.dump({k: [bool(x) for x in v["_pred"]] for k, v in R.items() if "_pred" in v} | {"gold": g, "image_id": [q["image_id"] for q in qt]},
              open(f"{V1}/experiments/predictions/aggregation_{name}.json", "w"))
# empirical dependence of leaf false positives at the A0 DEV threshold (o1)
t0 = RES["o1"]["A0 max score (original)"]["tau"]
fp = np.array([[float(s_f(i, c) > t0 and c not in GOLD[i]) for c in LEAVES] for i in test_imgs])
neg = np.array([[float(c not in GOLD[i]) for c in LEAVES] for i in test_imgs])
per_img = fp.sum(1); p_leaf = fp.sum() / neg.sum()
RES["_dependence"] = {"leaf_fp_rate": float(p_leaf), "mean_fp_per_image": float(per_img.mean()), "var_fp_per_image": float(per_img.var()),
                      "binomial_var_if_independent": float((neg.sum(1) * p_leaf * (1 - p_leaf)).mean()),
                      "dispersion_ratio": float(per_img.var() / max(1e-9, (neg.sum(1) * p_leaf * (1 - p_leaf)).mean()))}
def cc_ece(CAL, feat, imgs, pos):     # class-conditional ECE: bins over the instances of one class only (added after the preliminary review)
    P = [(prob(CAL, feat, i, c), c in GOLD[i]) for i in imgs for c in LEAVES if (c in GOLD[i]) == pos]; bins = collections.defaultdict(list)
    for p_, y in P: bins[min(int(p_ * 10), 9)].append((p_, y))
    return sum(len(b_) / len(P) * abs(st.mean(p_ for p_, _ in b_) - st.mean(y for _, y in b_)) for b_ in bins.values())
def reliability(CAL, feat, imgs):
    P = [(prob(CAL, feat, i, c), c in GOLD[i]) for i in imgs for c in LEAVES]; bins = collections.defaultdict(list)
    for p_, y in P: bins[min(int(p_ * 10), 9)].append((p_, y))
    return {str(k): {"n": len(v), "mean_p": st.mean(p_ for p_, _ in v), "freq": st.mean(y for _, y in v)} for k, v in sorted(bins.items())}
RES["_calibration"] = {"leaf_ECE_dev_A1": leaf_ece(CAL1, feat1, dev_imgs), "leaf_ECE_test_A1": leaf_ece(CAL1, feat1, test_imgs),
                       "leaf_ECE_test_A4": leaf_ece(CAL2, feat2, [i for i in test_imgs if i in OW]),
                       "ECE_positives_test_A4": cc_ece(CAL2, feat2, test_imgs, True), "ECE_negatives_test_A4": cc_ece(CAL2, feat2, test_imgs, False),
                       "ECE_positives_test_A1": cc_ece(CAL1, feat1, test_imgs, True), "reliability_test_A4": reliability(CAL2, feat2, test_imgs)}
os.makedirs(f"{V1}/results/TABLE_DATA", exist_ok=True); json.dump(RES, open(f"{V1}/results/TABLE_DATA/aggregation.json", "w"), indent=1)
for n, r in RES.items():
    if n.startswith("_"): print(n, r); continue
    print("==", n, "n_test", r["_n_test"])
    for k, v in r.items():
        if k.startswith("_"): continue
        if "acc" in v: print(f"  {k:52s} dev {v.get('dev_acc', float('nan')):.1f} acc {v['acc']:.1f}" + (f" conflict {v['conflict']:.1f}" if v.get("conflict") is not None else "") + ("  " + str({b: (round(x['acc'], 1) if x['acc'] is not None else None, round(x['fpr'], 1)) for b, x in v['by_k'].items()}) if 'by_k' in v else "") + (f" visited {v['mean_leaves_visited']:.2f}/{v['mean_leaves_exhaustive']:.2f} same={v['identical_to_A1']}" if 'mean_leaves_visited' in v else ""))
        else: print("  ", k, [(round(c['coverage'], 1), round(c['risk'], 1)) for c in v["curve"]])

# DEV-based selection of the V1 aggregation variant (mean DEV accuracy over o1, o2, WordNet; OpenImages kept as an untouched external check)
cands = ["A0 max score (original)", "A1 max calibrated p", "A2 noisy-OR calibrated", "A3 set-size-aware threshold", "A4 max two-source p"]
sel = max(cands, key=lambda k: st.mean(RES[n][k]["dev_acc"] for n in ("o1", "o2", "WordNet")))
RES["_selection"] = {"rule": "max mean DEV accuracy over o1, o2, WordNet", "dev_means": {k: st.mean(RES[n][k]["dev_acc"] for n in ("o1", "o2", "WordNet")) for k in cands}, "selected": sel}
json.dump(RES, open(f"{V1}/results/TABLE_DATA/aggregation.json", "w"), indent=1); print("SELECTED (DEV):", sel, RES["_selection"]["dev_means"])
