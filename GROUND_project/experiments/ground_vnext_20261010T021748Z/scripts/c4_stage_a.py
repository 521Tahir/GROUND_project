"""C4 Stage A (CPU, DEV analysis set from A1): cross-fitted hallucination detection with ontology context features (registered in C4 proposal)."""
import json, os, random, sys, collections, math
sys.path.insert(0, "/home/tahirahmad/GROUND_project")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from ground.ontology.store import TBox
from ground.eval.extractor import ConsistencyChecker, _norm_words
R = os.environ["GROUND_RESULTS"]; W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"
tb = TBox.load(os.environ["GROUND_CKPT"] + "/geometry_v23_s0/tbox_train_pruned.json"); names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
anc = tb.sub_closure(); chk = ConsistencyChecker(tb, strict=False)
GENERIC = {"part", "section", "piece", "portion", "thing", "object", "whole", "entity", "physical entity", "artifact", "unit", "matter", "substance", "food", "region", "place", "area", "location", "structure"}
def lift(c): return {c} | anc.get(c, set())
def build_links(role_ax, perm=None):
    L = collections.defaultdict(set)
    for h, r, t in map(tuple, role_ax):
        if names[t] in GENERIC or names[h] in GENERIC: continue
        if perm is not None: t = perm[t]
        L[h].add(t); L[t].add(h)
    return L
rng = np.random.default_rng(0); perm = rng.permutation(len(names))
LINK = {"real": build_links(tb.role_ax), "shuffled": build_links(tb.role_ax, perm)}
def implied(c, ctx, L):
    lc = lift(c); n = 0
    for x in ctx:
        if x == c or x in lc: continue
        lx = lift(x)
        if any(t in lx for a in lc for t in L.get(a, ())): n += 1
    return n
# captions for the analysis runs
caps = {}
for run in {json.loads(l)["run"] for s in (0, 1, 2) for l in open(f"/home/tahirahmad/GROUND_Code-Cursor/experiments/caption_evidence/gx23c8_s{s}/mentions.jsonl")}:
    p = f"{R}/G06/{run}/predictions.jsonl"
    for l in open(p): r = json.loads(l); caps[(run, r["image_id"])] = r["caption"]
rows = [json.loads(l) for l in open(f"{W}/runs/A1_ancestor_bound/mentions_with_ancestors.jsonl")]
ctx_cache = {}
X, y, groups, objs = [], [], [], []
for r in rows:
    key = (r["run"], r["image_id"]); cap = caps[key]
    if key not in ctx_cache: ctx_cache[key] = {h[2] for h in chk.matcher.find(_norm_words(cap)) if names[h[2]] not in GENERIC}
    c = idx.get(r["object"])
    X.append([r["m"], implied(c, ctx_cache[key], LINK["real"]) if c is not None else 0, implied(c, ctx_cache[key], LINK["shuffled"]) if c is not None else 0])
    y.append(r["halluc"]); groups.append(key); objs.append(r["object"])
X = np.array(X, float); y = np.array(y); G = sorted(set(groups)); gi = {g: i for i, g in enumerate(G)}; gid = np.array([gi[g] for g in groups])
fold = np.random.default_rng(1).permutation(len(G)) % 5; F = fold[gid]
# taxonomy-pooled bias, computed on training folds only
par = {}
for a, b in map(tuple, tb.sub): par.setdefault(a, []).append(b)
shuf_par = {a: [int(perm[p]) for p in ps] for a, ps in par.items()}
def pooled_bias(train_idx, parents, k=5.0):
    cnt = collections.Counter(); hal = collections.Counter(); g = y[train_idx].mean()
    for i in train_idx:
        c = idx.get(objs[i]);
        if c is None: continue
        for a in [c] + list(parents.get(c, [])): cnt[a] += 1; hal[a] += y[i]
    def b(c, depth=0):
        if c is None: return g
        prior = np.mean([b(p, depth + 1) for p in parents.get(c, [])]) if (parents.get(c) and depth < 2) else g
        return (hal[c] + k * prior) / (cnt[c] + k)
    return b
def oof(cols, bias_mode=None):
    p = np.zeros(len(y))
    for f in range(5):
        tr, te = np.where(F != f)[0], np.where(F == f)[0]
        Xt, Xe = X[tr][:, cols], X[te][:, cols]
        if bias_mode:
            pb = pooled_bias(tr, {"real": par, "shuffled": shuf_par, "flat": {}}[bias_mode])
            lg = lambda i: math.log(max(1e-4, pb(idx.get(objs[i]))) / max(1e-4, 1 - pb(idx.get(objs[i]))))
            Xt = np.c_[Xt, [lg(i) for i in tr]]; Xe = np.c_[Xe, [lg(i) for i in te]]
        m = LogisticRegression(max_iter=1000).fit(Xt, y[tr]); p[te] = m.predict_proba(Xe)[:, 1]
        if f == 0 and len(cols) > 1: print("   coef", cols, bias_mode, np.round(m.coef_, 3))
    return p
P = {"m": oof([0]), "m+I_real": oof([0, 1]), "m+I_shuffled": oof([0, 2]), "m+bias_real": oof([0], "real"), "m+bias_flat": oof([0], "flat"), "m+bias_shuffled": oof([0], "shuffled"), "m+I_real+bias_real": oof([0, 1], "real")}
auc = {k: roc_auc_score(y, v) for k, v in P.items()}
def boot(a, b, B=2000):
    r = np.random.default_rng(0); d = []
    for _ in range(B):
        s = r.integers(0, len(G), len(G)); m_ = np.concatenate([np.where(gid == g)[0] for g in s])
        if y[m_].min() == y[m_].max(): continue
        d.append(roc_auc_score(y[m_], P[a][m_]) - roc_auc_score(y[m_], P[b][m_]))
    d = sorted(d); return round(auc[a] - auc[b], 4), [round(d[int(.025 * len(d))], 4), round(d[int(.975 * len(d)) - 1], 4)]
print("AUC", {k: round(v, 4) for k, v in auc.items()})
res = {"auc": auc}
for a, b in [("m+I_real", "m"), ("m+I_real", "m+I_shuffled"), ("m+bias_real", "m"), ("m+bias_real", "m+bias_flat"), ("m+bias_real", "m+bias_shuffled"), ("m+I_real+bias_real", "m")]:
    res[f"{a} - {b}"] = boot(a, b); print(f"{a} - {b}: {res[f'{a} - {b}']}")
I = X[:, 1]; print("implied>0 share:", round(float((I > 0).mean()), 3), "halluc rate implied>0 vs =0:", round(float(y[I > 0].mean()), 3), round(float(y[I == 0].mean()), 3))
os.makedirs(W + "/runs/C4_stage_a", exist_ok=True); json.dump(res, open(W + "/runs/C4_stage_a/metrics.json", "w"), indent=1)
np.save(W + "/runs/C4_stage_a/oof.npy", np.c_[y, *[P[k] for k in P]])
