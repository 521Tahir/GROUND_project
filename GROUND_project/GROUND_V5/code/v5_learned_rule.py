"""Exploratory (post-hoc): a LEARNED decision rule over the same leaf probabilities, as a control for the hand-designed decision family.
Features per question (all computable from the calibrated leaf probabilities and the compiled formula, no gold): the lower/upper value under
every aggregation candidate of the family, the band answer of the deployed band (one-hot), and formula statistics (leaves, external names,
repeated variables, negations, partial status). Models: multinomial logistic regression (C chosen by 5-fold CV over DEV images) and a small
MLP (hidden 32, early stopping), trained on DEV only; TEST scored once. Compared with the deployed member by a two-way bootstrap.
Usage: python3 v5_learned_rule.py [v5|v3]  -> GROUND_V5/results/v5_learned_rule_<set>.json"""
import json, os, sys, hashlib, collections, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
SET = sys.argv[1] if len(sys.argv) > 1 else "v5"
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import Agg, bounds, leaves_of, externals_of, occurrences
from ground_v5.family import Family, metrics3
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; OV = f"{W}/ontocontrol/{SET}"; CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json"))
V2src = open(f"{ROOT}/GROUND_V2/code/evaluation/v2_heldout.py").read(); H = {}
exec(V2src[:V2src.index("# ---------------- fresh evidence ----------------")], H); exec(V2src[V2src.index("def boot2"):V2src.index("def run(")], H)
LEAVES, boot2 = H["LEAVES"], H["boot2"]
P = {int(i): v for i, v in json.load(open(f"{W}/ontocontrol/v5/calib/{SET}_A5.json")).items()}; p = lambda i, c: P[i][c]
J = json.load(open(f"{OV}/images.json")); DEV = [i for i in J["dev"] if i in P]
tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
ld = lambda sp, sfx: [q for q in map(json.loads, open(f"{OV}/{sp}_user_{sfx}.jsonl")) if q["image_id"] in P]
AGGS = [Agg(k["kind"], k.get("L", 1.0)) for k in CFG["agg_candidates"]]
DEP = json.load(open(f"{V5}/results/v5_confirmatory.json" if SET == "v5" else f"{V5}/results/v5_confirmatory_v3.json"))
def pboot(d, imgs, cats): b = boot2(imgs, cats, d); return {"delta": 100 * float(np.mean(d)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "p_one_sided": float(max(1e-4, np.mean(b <= 0)))}
def neg_count(f):
    k = next(iter(f)); return (1 if k == "not" else 0) + (neg_count(f["not"]) if k == "not" else sum(neg_count(x) for x in f[k]) if k in ("and", "or") else 0)
OUT = {"status": "exploratory, post-hoc; learned control for the decision family", "set": SET, "benchmarks": {}}
for bench, sfx, mode in (("PartialMix-V5", "partialmix", "three"), ("Bool-V5", "boolv3", "forced")):
    Uo = json.load(open(f"{OV}/user_ontology_{sfx}.json")); C = Compiler(tb(Uo), LEAVES); qd, qt = ld("dev", sfx), ld("test", sfx)
    FORMS = {q["category"]: concept_formula(C, q["category"]) for q in qd + qt}; fam = Family(CFG, p, FORMS, LEAVES)
    bb = DEP[bench]["selected"]["op"].get("band") or DEP[bench]["dev_selection"][[d["member"] for d in DEP[bench]["dev_selection"]].index("band")]["op"]["band"]
    def feats(qs):
        X = []
        B = {a: fam.agg_bounds(qs, a) for a in AGGS}; ba = fam.band_answers(qs, bb[0], bb[1])
        for k, q in enumerate(qs):
            f = FORMS[q["category"]]; occ = occurrences(f); row = []
            for a in AGGS: lo, hi = B[a][k]; row += [lo, hi, hi - lo]
            row += [ba[k] == "YES", ba[k] == "NO", ba[k] == "UNKNOWN", len(leaves_of(f)), len(externals_of(f)), sum(1 for v in occ.values() if v > 1), neg_count(f), len(externals_of(f)) > 0]
            X.append(row)
        return np.array(X, float)
    Xd, Xt = feats(qd), feats(qt)
    LAB = ["NO", "UNKNOWN", "YES"]   # integer labels (sklearn's early stopping needs numeric targets); decoded for the three-state metrics
    if mode == "three": yd = np.array([LAB.index(q["gold3"]) for q in qd]); yt = np.array([LAB.index(q["gold3"]) for q in qt])
    else: yd = np.array([int(q["gold"]) for q in qd]); yt = np.array([int(q["gold"]) for q in qt])
    fold = np.array([int(hashlib.sha1(f"v5cv|{q['image_id']}".encode()).hexdigest(), 16) % 5 for q in qd])
    def cv(make):
        accs = []
        for k in range(5):
            m = make().fit(Xd[fold != k], yd[fold != k]); accs.append(float(np.mean(m.predict(Xd[fold == k]) == yd[fold == k])))
        return 100 * float(np.mean(accs))
    res = {}; best = None
    for Cc in (0.01, 0.1, 1.0, 10.0, 100.0):
        s = cv(lambda Cc=Cc: make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=5000)))
        res[f"logreg_C{Cc:g}_cv"] = s
        if best is None or s > best[0] + 1e-9: best = (s, Cc)
    mlp_cv = cv(lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), early_stopping=True, random_state=0, max_iter=2000)))
    models = {"logistic regression (CV-selected C)": make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=5000)),
              "MLP (32 hidden)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), early_stopping=True, random_state=0, max_iter=2000))}
    dep = DEP[bench]["methods"]["GROUND-ONTO V5"]; dep_acc = dep.get("acc3", dep.get("acc"))
    # deployed member's per-question correctness on the same TEST questions (re-evaluated with the family closure)
    CAND, order, _, _ = (fam.select_three if mode == "three" else fam.select_forced)(qd, DEV); sel = DEP[bench]["selected"]["member"]
    pred_dep = CAND[sel][2](qt); ok_dep = np.array([(a == q["gold3"]) if mode == "three" else (bool(a) == q["gold"]) for a, q in zip(pred_dep, qt)], float)
    imgs = [q["image_id"] for q in qt]; cats = [q["category"] for q in qt]
    out = {"n_dev": len(qd), "n_test": len(qt), "n_features": int(Xd.shape[1]), "deployed": {"member": sel, "acc": 100 * float(ok_dep.mean()), "acc_reported": dep_acc}, "cv_dev": {**res, "mlp_cv": mlp_cv, "logreg_selected_C": best[1]}, "learned": {}}
    for name, m in models.items():
        m.fit(Xd, yd); pr = m.predict(Xt); ok = (pr == yt).astype(float)
        r = {"acc": 100 * float(ok.mean()), **pboot(ok_dep - ok, imgs, cats)}
        if mode == "three": r.update({k: v for k, v in metrics3([LAB[int(x)] for x in pr], qt).items() if k != "acc3"})
        out["learned"][name] = r
    OUT["benchmarks"][bench] = out
    print(bench, "deployed", sel, round(out["deployed"]["acc"], 2), "| learned", {k: round(v["acc"], 2) for k, v in out["learned"].items()}, "| delta deployed-learned", {k: (round(v["delta"], 2), [round(x, 2) for x in v["ci95"]]) for k, v in out["learned"].items()})
json.dump(OUT, open(f"{V5}/results/v5_learned_rule_{SET}.json", "w"), indent=1); print("wrote", SET)
