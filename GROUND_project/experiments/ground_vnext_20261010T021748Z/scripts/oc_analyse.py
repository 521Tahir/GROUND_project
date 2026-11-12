"""OntoControl analysis (decision rules fixed before scores existed). Thresholds fitted on DEV only, applied to TEST."""
import json, math, random, collections, statistics as st, csv
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"
import os as _os; SFX = _os.environ.get("OC_SUFFIX", ""); U = json.load(open(O + f"/user_ontology{SFX}.json")); CT = json.load(open(O + f"/control_ontology{SFX}.json"))
L = {json.loads(l)["image_id"]: json.loads(l) for l in open(O + "/leafscores_fast_gx23_s0.jsonl")}
COCO = sorted(next(iter(L.values()))["m"]); rng = random.Random(0); perm = COCO[:]; rng.shuffle(perm); SH = dict(zip(COCO, perm))
A, B, Cc = 0.7005, 0.8221, 1.1399                                   # released config-A claim-fusion coefficients (DEV-fitted earlier; frozen)
def leaf(iid, c, how):
    r = L[iid]; m = r["m"][c]; e = r["e_hat"].get(c)
    if how == "verify": return m
    if how == "lens": return -9.0 if e is None else math.log(max(e, 1e-4) / max(1 - e, 1e-4))
    return A * m + B * (e or 0.0) + Cc                               # fused logit
LLMC = json.load(open(O + f"/llm_compiled{SFX}.json")) if _os.path.exists(O + f"/llm_compiled{SFX}.json") else {}
def ground_score(q, how, onto, shuffled=False, llm=None):
    mem = onto[q["category"]]["members"] if llm is None else (LLMC.get(f"{llm}:{q['category']}", {}).get("members") or [])
    if not mem: return -99.0
    if shuffled: mem = [SH[c] for c in mem]
    return max(leaf(q["image_id"], c, how) for c in mem)
def load(split, kind):
    qs = [json.loads(l) for l in open(f"{O}/baselines_{split}_{kind}{SFX}.jsonl")]
    return [q for q in qs if q["image_id"] in L]
def scores(qs, onto, kind):
    S = {"B0 no definitions": [q["m_B0"] for q in qs], "B1 rules in context (KG/Ontology-RAG, oracle retrieval)": [q["m_B1_rules"] for q in qs]}
    if kind == "user": S["B1 compiled member list in context (ablation)"] = [q["m_B1_compiled"] for q in qs]
    if LLMC: S["B2 LLM-compiled members + same grounded evidence (VisProg-style)"] = [ground_score(q, "fused", onto, llm=kind) for q in qs]
    for how in ("verify", "lens", "fused"):
        S[f"GROUND-ONTO ({how})"] = [ground_score(q, how, onto) for q in qs]
        S[f"GROUND-ONTO ({how}) SHUFFLED ontology"] = [ground_score(q, how, onto, True) for q in qs]
    return S
def metr(s, g, t):
    p = [x > t for x in s]; tp = sum(a and b for a, b in zip(p, g)); fp = sum(a and not b for a, b in zip(p, g)); fn = sum((not a) and b for a, b in zip(p, g))
    acc = sum(a == b for a, b in zip(p, g)) / len(g); P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {"acc": 100 * acc, "f1": 100 * 2 * P * R / max(P + R, 1e-9), "precision": 100 * P, "recall": 100 * R, "yes_rate": 100 * sum(p) / len(p)}
def fit_t(s, g):
    cands = sorted(set(round(x, 3) for x in s)); best = max(cands, key=lambda t: metr(s, g, t)["acc"]) if cands else 0.0; return best
res = {}; table = []
for kind, onto in (("user", U), ("control", CT)):
    dev, test = load("dev", kind), load("test", kind); Sd, St = scores(dev, onto, kind), scores(test, onto, kind)
    gd, gt = [q["gold"] for q in dev], [q["gold"] for q in test]
    for name in St:
        t = fit_t(Sd[name], gd); row = {"ontology": kind, "method": name, "threshold_dev": t, "n_test": len(test), **{k: round(v, 1) for k, v in metr(St[name], gt, t).items()}}
        if kind == "user":
            for fam in ("F1", "F2", "F3", "F4"):
                idx = [i for i, q in enumerate(test) if q["family"] == fam]; row[f"acc_{fam}"] = round(metr([St[name][i] for i in idx], [gt[i] for i in idx], t)["acc"], 1)
            idx = [i for i, q in enumerate(test) if q["conflict"]]; row["acc_conflict"] = round(metr([St[name][i] for i in idx], [gt[i] for i in idx], t)["acc"], 1); row["n_conflict"] = len(idx)
        row["acc_uncalibrated_t0"] = round(metr(St[name], gt, 0.0)["acc"], 1) if "SHUFFLED" not in name else ""
        table.append(row)
    res[kind] = {"dev": Sd, "test": St, "gold_test": gt, "test_q": test}
with open(W + f"/ontocontrol/RESULTS_TABLE{SFX}.csv", "w", newline="") as f:
    keys = sorted({k for r in table for k in r}, key=lambda k: (k not in ("ontology", "method"), k)); w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(table)
for kind in ("user", "control"):
    print(f"\n=== {kind} ontology (TEST, thresholds fitted on DEV) ===")
    for r in [r for r in table if r["ontology"] == kind]:
        extra = f" | F1 {r.get('acc_F1')} F2 {r.get('acc_F2')} F3 {r.get('acc_F3')} F4 {r.get('acc_F4')} conflict {r.get('acc_conflict')} (n={r.get('n_conflict')})" if kind == "user" else ""
        print(f"{r['method'][:58]:58s} acc {r['acc']:5.1f} F1 {r['f1']:5.1f} P {r['precision']:5.1f} R {r['recall']:5.1f}{extra}")
# paired image-clustered bootstrap: best GROUND-ONTO vs best baseline (selected by DEV accuracy)
for kind in ("user", "control"):
    S, gt, test = res[kind]["test"], res[kind]["gold_test"], res[kind]["test_q"]; Sd = res[kind]["dev"]; gd = [None]
    rows = [r for r in table if r["ontology"] == kind]
    def dev_acc(name):
        dq = load("dev", kind); g = [q["gold"] for q in dq]; return metr(Sd[name], g, fit_t(Sd[name], g))["acc"]
    gnames = [n for n in S if n.startswith("GROUND") and "SHUFFLED" not in n]; bnames = [n for n in S if n.startswith("B")]
    G_ = max(gnames, key=dev_acc); B_ = max(bnames, key=dev_acc); tG = next(r["threshold_dev"] for r in rows if r["method"] == G_); tB = next(r["threshold_dev"] for r in rows if r["method"] == B_)
    imgs = sorted({q["image_id"] for q in test}); by = collections.defaultdict(list)
    for i, q in enumerate(test): by[q["image_id"]].append(i)
    r2 = random.Random(0); ds = []
    for _ in range(2000):
        ii = [j for im in (imgs[r2.randrange(len(imgs))] for _ in imgs) for j in by[im]]
        ds.append(metr([S[G_][j] for j in ii], [gt[j] for j in ii], tG)["acc"] - metr([S[B_][j] for j in ii], [gt[j] for j in ii], tB)["acc"])
    ds.sort(); d0 = metr(S[G_], gt, tG)["acc"] - metr(S[B_], gt, tB)["acc"]
    print(f"\n[{kind}] DEV-selected GROUND: {G_} vs DEV-selected baseline: {B_}: test acc diff {d0:+.2f} pp, 95% CI [{ds[50]:+.2f}, {ds[1949]:+.2f}] (image-clustered, B=2000)")
