"""V5 leaf evidence: calibrated leaf probabilities from the four ontology-independent sources (Qwen2.5-VL-7B yes/no margin, OWLv2-large max
box score, OWLv2 2x2-tile maximum, Grounding-DINO-base max score) for one image set (v3 | v2 | hist | v5). Calibrator = the V3 recipe (pooled
L2 logistic + per-leaf offset when a leaf has >= 3 DEV positives) with more features, fitted on the SET'S OWN DEV leaf labels only
(exhaustive COCO labels; TEST labels are never read for fitting). Variants, each a separate probability table:
  A4h   V3's calibrator (historical DEV, two features) applied unchanged (reference)
  A4    two features (margin, OWLv2) refitted on this set's DEV
  A5    four features (margin, OWLv2, tiles, Grounding-DINO)
  DET   detectors only (OWLv2, tiles, Grounding-DINO)  -- ablation: no MLLM
  MLLM  sigmoid(margin), no calibrator                 -- ablation: no detector, no calibrator
Writes ontocontrol/v5/calib/<set>_<variant>.json ({image_id: {leaf: p}}) and GROUND_V5/results/v5_evidence_<set>.json (leaf-level
TEST metrics: AUROC, Brier, ECE (15 bins), mean p on positives, FNR at p <= 0.5, FPR at p > 0.5)."""
import json, os, sys, math, collections
import numpy as np
SET = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OC_V5_SET", "v3")
ROOT = "/home/tahirahmad/GROUND_project"; W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; O = f"{W}/ontocontrol"; EV = f"{O}/v5/evidence"; CAL = f"{O}/v5/calib"; os.makedirs(CAL, exist_ok=True)
V2 = f"{ROOT}/GROUND_V2"; src = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}
exec(src[:src.index("# ---------------- fresh evidence ----------------")], H)          # LEAVES, GOLD (train+val), fit_lr, sig, pooled/OFF (A4h)
LEAVES, GOLD, fit_lr, sig, pooled_h, OFF_h = H["LEAVES"], H["GOLD"], H["fit_lr"], H["sig"], H["pooled"], H["OFF"]
jl = lambda p, key: {json.loads(l)["image_id"]: json.loads(l)[key] for l in open(p)}
if SET in ("v3", "v2", "v5"):
    J = json.load(open(f"{O}/{SET}/images.json")); DEV, TEST = J["dev"], J["test"]
    M7 = jl(f"{O}/{SET}/leaves_qwen7b.jsonl", "m") if SET != "v5" else jl(f"{EV}/v5_m7_coco.jsonl", "m")
else:
    LF = jl(f"{O}/leafscores_fast_gx23_s0.jsonl", "split"); DEV = sorted(i for i, s in LF.items() if s == "dev"); TEST = sorted(i for i, s in LF.items() if s == "test")
    M7 = jl(f"{O}/gen_qwen2_5_vl_7b_leaves.jsonl", "m")
OWL = jl(f"{EV}/{SET}_owl_coco.jsonl", "s"); TIL = jl(f"{EV}/{SET}_owl_tiles.jsonl", "s"); GD = jl(f"{EV}/{SET}_gdino_coco.jsonl", "s")
IM = [i for i in DEV + TEST if i in M7 and i in OWL and i in TIL and i in GD]
missing = [i for i in DEV + TEST if i not in IM]
if missing: print(f"WARNING {len(missing)} images lack complete evidence; proceeding with {len(IM)}")
DEVr = [i for i in DEV if i in IM]; TESTr = [i for i in TEST if i in IM]
FEAT = {"A4": lambda i, c: [M7[i][c], OWL[i].get(c, 0.0)], "A5": lambda i, c: [M7[i][c], OWL[i].get(c, 0.0), TIL[i].get(c, 0.0), GD[i].get(c, 0.0)],
        "DET": lambda i, c: [OWL[i].get(c, 0.0), TIL[i].get(c, 0.0), GD[i].get(c, 0.0)]}
def fit(feat):
    X = [feat(i, c) + [1.0] for i in DEVr for c in LEAVES]; Y = [c in GOLD[i] for i in DEVr for c in LEAVES]; pool = fit_lr(X, Y); off = {}
    for c in LEAVES:
        xs = np.array([feat(i, c) + [1.0] for i in DEVr]); ys = [c in GOLD[i] for i in DEVr]
        if sum(ys) >= 3: off[c] = fit_lr(np.c_[xs @ pool, np.ones(len(xs))], ys, l2=5.0)
    def pv(i, c):
        z = float(np.array(feat(i, c) + [1.0]) @ pool)
        if c in off: z = float(np.array([z, 1.0]) @ off[c])
        return sig(z)
    return pv, {"pooled": pool.tolist(), "n_leaf_offsets": len(off), "offsets": {c: o.tolist() for c, o in off.items()}}
def p_a4h(i, c):
    z = float(np.array([M7[i][c], OWL[i].get(c, 0.0), 1.0]) @ pooled_h)
    if c in OFF_h: z = float(np.array([z, 1.0]) @ OFF_h[c])
    return sig(z)
def auroc(s, y):
    s = np.asarray(s); y = np.asarray(y, bool); o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    for v in np.unique(s[np.r_[True, np.diff(np.sort(s)) == 0]]): m = s == v; r[m] = r[m].mean()
    npos, nneg = y.sum(), (~y).sum(); return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
def metrics(pv, imgs):
    s = np.array([pv(i, c) for i in imgs for c in LEAVES]); y = np.array([c in GOLD[i] for i in imgs for c in LEAVES])
    bins = np.minimum((s * 15).astype(int), 14); ece = sum(abs(y[bins == b].mean() - s[bins == b].mean()) * (bins == b).mean() for b in range(15) if (bins == b).any())
    return {"n": int(len(s)), "positives": int(y.sum()), "auroc": auroc(s, y), "brier": float(np.mean((s - y) ** 2)), "ece15": float(ece), "mean_p_pos": float(s[y].mean()),
            "fnr_at_0.5": float((s[y] <= 0.5).mean()), "fpr_at_0.5": float((s[~y] > 0.5).mean())}
OUT = {"set": SET, "n_dev": len(DEVr), "n_test": len(TESTr), "missing_evidence_images": len(missing), "variants": {}}
tables = {"A4h": p_a4h, "MLLM": lambda i, c: sig(M7[i][c])}
for v, feat in FEAT.items():
    tables[v], info = fit(feat); OUT["variants"][v] = {"fit": {"pooled": info["pooled"], "n_leaf_offsets": info["n_leaf_offsets"]}}
    json.dump({"variant": v, "features": {"A4": ["m7", "owl"], "A5": ["m7", "owl", "tiles", "gdino"], "DET": ["owl", "tiles", "gdino"]}[v], **info}, open(f"{CAL}/{SET}_{v}_calibrator.json", "w"))
for v, pv in tables.items():
    OUT["variants"].setdefault(v, {})["test"] = metrics(pv, TESTr); OUT["variants"][v]["dev"] = metrics(pv, DEVr)
    json.dump({str(i): {c: round(pv(i, c), 6) for c in LEAVES} for i in IM}, open(f"{CAL}/{SET}_{v}.json", "w"))
    print(v, {k: round(x, 4) if isinstance(x, float) else x for k, x in OUT["variants"][v]["test"].items()}, flush=True)
os.makedirs(f"{ROOT}/GROUND_V5/results", exist_ok=True); json.dump(OUT, open(f"{ROOT}/GROUND_V5/results/v5_evidence_{SET}.json", "w"), indent=1); print("wrote", SET)
