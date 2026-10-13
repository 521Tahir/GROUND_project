"""M7: calibration and confidence reliability of leaf evidence (historical COCO-train2014 OntoControl images; the fresh held-out images are
evaluated by v2_heldout.py with the calibrator frozen here).
Calibrators, all fitted on DEV leaf labels only (150 images x 80 leaves); model selection by 5-fold image-grouped cross-validation on DEV:
  A1     per-leaf Platt on the fused MLLM score with pooled shrinkage (V1)
  A4     A1 + OWLv2 score as a second feature (V1, selected in V1 by query accuracy)
  A4b    A4 with class-balanced weights (positives up-weighted to equal total weight)         [V2 candidate]
  A4iso  A4 pooled logit followed by isotonic regression (pool-adjacent-violators)           [V2 candidate]
Metrics on TEST leaf instances (300 images x 80 leaves), overall and stratified:
  Brier, NLL, ECE (15 equal-width bins; also equal-mass bins), class-conditional ECE, FPR/FNR at the DEV operating threshold, AUROC,
  reliability diagram data; strata: positive/negative, rare/common leaves (DEV prevalence tertiles), object size (largest instance: small < 32^2,
  medium < 96^2, large), ontology category size (leaf in a category of size 1-3 / 4-7 / 8+ in o1), backbone (LLaVA-1.5 / InternVL2.5 plain leaf
  margins, Platt-calibrated on DEV), detector usefulness (MLLM-only vs two-source where the sources disagree).
Writes GROUND_V2/results/TABLE_DATA/m7_calibration.json and GROUND_V2/results/FIGURE_DATA/reliability.json."""
import json, os, sys, math, collections, zipfile
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
os.makedirs(V2 + "/results/FIGURE_DATA", exist_ok=True)
def sig(z): return 1 / (1 + np.exp(-z))
def fit_lr(X, y, w=None, l2=1.0, iters=200):
    X = np.asarray(X, float); y = np.asarray(y, float); w = np.ones(len(y)) if w is None else np.asarray(w, float); b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ b); g = X.T @ (w * (p - y)) + l2 * np.r_[b[:-1], 0]; Hm = X.T @ (X * (w * p * (1 - p))[:, None]) + l2 * np.diag(np.r_[np.ones(len(b) - 1), 0]) + 1e-6 * np.eye(len(b))
        b -= np.linalg.solve(Hm, g)
    return b
def pav(x, y):                       # isotonic regression (increasing), returns breakpoints
    o = np.argsort(x); xs, ys = np.asarray(x)[o], np.asarray(y, float)[o]; blocks = [[ys[i], 1, xs[i], xs[i]] for i in range(len(xs))]; st = []
    for b in blocks:
        st.append(b)
        while len(st) > 1 and st[-2][0] / st[-2][1] > st[-1][0] / st[-1][1]:
            a = st.pop(); c = st.pop(); st.append([a[0] + c[0], a[1] + c[1], c[2], a[3]])
    return np.array([(b[2] + b[3]) / 2 for b in st]), np.array([b[0] / b[1] for b in st])
def iso_apply(bp, z): xs, vs = bp; return np.interp(z, xs, vs)
def leaf_feats(i, c): return [s_f(i, c), OW[i].get(c, 0.0), 1.0]
# ---------------- calibrator families ----------------
def fit_family(name, imgs):
    X = np.array([leaf_feats(i, c) for i in imgs for c in LEAVES]); y = np.array([c in GOLD[i] for i in imgs for c in LEAVES], float)
    leaf = np.array([c for i in imgs for c in LEAVES])
    if name == "A1": Xf = X[:, [0, 2]]
    else: Xf = X
    w = None
    if name == "A4b": w = np.where(y == 1, (1 - y.mean()) / max(y.mean(), 1e-9), 1.0)
    pooled = fit_lr(Xf, y, w)
    offs = {}
    for c in LEAVES:
        m = leaf == c
        if y[m].sum() < 3: continue
        base = Xf[m] @ pooled; offs[c] = fit_lr(np.c_[base, np.ones(m.sum())], y[m], None if w is None else w[m], l2=5.0)
    model = {"name": name, "pooled": pooled, "offs": offs}
    if name == "A4iso":
        z = np.array([logit_of(model, i, c) for i in imgs for c in LEAVES]); model["iso"] = pav(z, y)
    return model
def logit_of(model, i, c):
    x = np.array(leaf_feats(i, c)); x = x[[0, 2]] if model["name"] == "A1" else x
    z = x @ model["pooled"]
    if c in model["offs"]: z = np.array([z, 1.0]) @ model["offs"][c]
    return float(z)
def p_of(model, i, c):
    z = logit_of(model, i, c)
    return float(iso_apply(model["iso"], z)) if "iso" in model else float(sig(z))
def metrics(P, Y, nb=15):
    P = np.clip(np.asarray(P, float), 1e-6, 1 - 1e-6); Y = np.asarray(Y, float)
    def ece(P_, Y_, mass=False):
        if len(P_) == 0: return None
        if mass: edges = np.quantile(P_, np.linspace(0, 1, nb + 1)); idx = np.clip(np.searchsorted(edges, P_, side="right") - 1, 0, nb - 1)
        else: idx = np.minimum((P_ * nb).astype(int), nb - 1)
        return float(sum(abs(P_[idx == b].mean() - Y_[idx == b].mean()) * (idx == b).mean() for b in range(nb) if (idx == b).any()))
    order = np.argsort(-P); tp = np.cumsum(Y[order]); fp = np.cumsum(1 - Y[order]); auc = float(np.trapz(tp / max(1, Y.sum()), fp / max(1, (1 - Y).sum()))) if 0 < Y.sum() < len(Y) else None
    return {"n": int(len(Y)), "pos": int(Y.sum()), "brier": float(np.mean((P - Y) ** 2)), "nll": float(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P))),
            "ece15": ece(P, Y), "ece15_mass": ece(P, Y, True), "ece_pos": ece(P[Y == 1], Y[Y == 1]), "ece_neg": ece(P[Y == 0], Y[Y == 0]),
            "mean_p_pos": float(P[Y == 1].mean()) if Y.sum() else None, "mean_p_neg": float(P[Y == 0].mean()), "auroc": auc}
# ---------------- 5-fold image-grouped CV on DEV for model selection ----------------
folds = [dev_imgs[k::5] for k in range(5)]; cv = {}
for name in ("A1", "A4", "A4b", "A4iso"):
    PP, YY = [], []
    for k in range(5):
        tr = [i for j, f in enumerate(folds) if j != k for i in f]; m = fit_family(name, tr)
        PP += [p_of(m, i, c) for i in folds[k] for c in LEAVES]; YY += [c in GOLD[i] for i in folds[k] for c in LEAVES]
    cv[name] = metrics(PP, YY)
sel = min(("A4", "A4b", "A4iso"), key=lambda n: cv[n]["nll"])          # pre-declared: DEV-CV negative log-likelihood among V2 candidates + A4
MODELS = {n: fit_family(n, dev_imgs) for n in ("A1", "A4", "A4b", "A4iso")}
OUT = {"dev_cv": cv, "selected_by_dev_cv_nll": sel}
# ---------------- TEST leaf metrics, overall and strata ----------------
prev = {c: np.mean([c in GOLD[i] for i in dev_imgs]) for c in LEAVES}; terc = np.quantile(list(prev.values()), [1 / 3, 2 / 3])
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cn = {c["id"]: c["name"] for c in inst["categories"]}; area = collections.defaultdict(float)
for a_ in inst["annotations"]: area[(a_["image_id"], cn[a_["category_id"]])] = max(area[(a_["image_id"], cn[a_["category_id"]])], a_["area"])
U1 = json.load(open(f"{O}/user_ontology.json")); catsize = collections.defaultdict(list)
for k, v in U1.items():
    for c in v["members"]: catsize[c].append(len(v["members"]))
def stratum_rows(i, c):
    s = {"all": True, "positive": c in GOLD[i], "negative": c not in GOLD[i], "rare": prev[c] <= terc[0], "common": prev[c] > terc[1]}
    if c in GOLD[i]:
        a_ = area[(i, c)]; s.update({"pos_small": a_ < 32 ** 2, "pos_medium": 32 ** 2 <= a_ < 96 ** 2, "pos_large": a_ >= 96 ** 2})
    ms = np.median(catsize[c]) if catsize[c] else 0
    s.update({"in_small_categories": 0 < ms <= 3, "in_large_categories": ms >= 8})
    return s
res = {}
for n, m in MODELS.items():
    P = {(i, c): p_of(m, i, c) for i in test_imgs for c in LEAVES}; strata = collections.defaultdict(lambda: ([], []))
    for (i, c), p in P.items():
        for k, v in stratum_rows(i, c).items():
            if v: strata[k][0].append(p); strata[k][1].append(c in GOLD[i])
    td = fit_tau([p_of(m, i, c) for i in dev_imgs for c in LEAVES], [c in GOLD[i] for i in dev_imgs for c in LEAVES])
    r = {k: metrics(*v) for k, v in strata.items()}
    yy = np.array([c in GOLD[i] for (i, c) in P]); pp = np.array(list(P.values()))
    r["operating_point"] = {"tau_dev": td, "fpr": float(100 * np.mean(pp[yy == 0] > td)), "fnr": float(100 * np.mean(pp[yy == 1] <= td))}
    r["threshold_sensitivity"] = {str(t): {"fpr": float(100 * np.mean(pp[yy == 0] > t)), "fnr": float(100 * np.mean(pp[yy == 1] <= t))} for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)}
    # risk-coverage of leaf decisions: abstain on the least confident fraction
    conf = np.abs(pp - td); o = np.argsort(-conf); err = ((pp > td) != yy)[o]
    r["risk_coverage"] = {str(cov): float(100 * err[:int(cov / 100 * len(err))].mean()) for cov in (100, 95, 90, 80, 60)}
    res[n] = r
    if n in ("A4", sel):
        bins = np.minimum((pp * 15).astype(int), 14)
        json.dump({"model": n, "bins": [{"b": int(b), "n": int((bins == b).sum()), "mean_p": float(pp[bins == b].mean()), "freq": float(yy[bins == b].mean())} for b in range(15) if (bins == b).any()]},
                  open(f"{V2}/results/FIGURE_DATA/reliability_{n}.json", "w"))
OUT["test_leaf"] = res
# ---------------- detector usefulness: where MLLM and detector disagree ----------------
td1 = res["A1"]["operating_point"]["tau_dev"]; dis = collections.Counter()
for i in test_imgs:
    for c in LEAVES:
        m1 = p_of(MODELS["A1"], i, c) > td1; d1 = OW[i].get(c, 0.0) > 0.3; y = c in GOLD[i]
        if m1 != d1: dis["disagree"] += 1; dis["mllm_right"] += (m1 == y); dis["detector_right"] += (d1 == y)
OUT["source_disagreement"] = dict(dis)
# ---------------- other backbones (plain leaf margins, Platt on DEV) ----------------
for bb in ("llava_1_5_7b", "internvl2_5_8b"):
    p = f"{O}/gen_{bb}_leaves.jsonl"
    if not os.path.exists(p): continue
    Mg = {json.loads(l)["image_id"]: json.loads(l)["m"] for l in open(p)}
    di = [i for i in dev_imgs if i in Mg]; ti = [i for i in test_imgs if i in Mg]
    b = fit_lr([[Mg[i][c], 1.0] for i in di for c in LEAVES], [c in GOLD[i] for i in di for c in LEAVES])
    P = [float(sig(np.array([Mg[i][c], 1.0]) @ b)) for i in ti for c in LEAVES]; Y = [c in GOLD[i] for i in ti for c in LEAVES]
    OUT.setdefault("backbones", {})[bb] = metrics(P, Y)
json.dump(OUT, open(V2 + "/results/TABLE_DATA/m7_calibration.json", "w"), indent=1, default=float)
print("DEV-CV:", {n: {k: round(v, 4) for k, v in r.items() if k in ("brier", "nll", "ece15", "ece_pos")} for n, r in cv.items()}, "selected", sel)
for n, r in res.items(): print(n, {k: round(r["all"][k], 4) for k in ("brier", "nll", "ece15", "ece15_mass", "ece_pos", "ece_neg", "auroc")}, "pos mean p", round(r["positive"]["mean_p_pos"], 3), r["operating_point"])
print("disagreement", OUT["source_disagreement"]); print("backbones", {k: round(v["ece_pos"], 3) for k, v in OUT.get("backbones", {}).items()})
