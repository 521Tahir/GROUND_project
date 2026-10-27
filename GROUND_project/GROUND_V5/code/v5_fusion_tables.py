"""Exploratory, post-hoc (after the confirmatory run): information-fusion effectiveness (Table A) and conflict robustness / acquisition (Table B)
on the Stage-B benchmarks (PartialMix-V5 three-state, Bool-V5 forced), with every operating point selected on V5 DEV only.

Leaf-probability tables (fitted on V5 DEV leaf labels only, v5_evidence.py recipe = pooled L2 logistic + per-leaf offsets unless stated):
  MLLM only                     sigmoid(Qwen2.5-VL-7B yes/no margin), no calibrator (existing table v5_MLLM)
  OWLv2 only                    logistic on the OWLv2-large max box score alone
  Existing logistic fusion      A4: margin + OWLv2 (the V3 two-feature calibrator refitted on V5 DEV; existing table v5_A4)
  Strong conventional fusion    gradient-boosted trees (HistGradientBoosting) on the four scores + leaf identity (categorical), DEV-fitted
  Reliability-aware baseline    per-source logistic probabilities combined in log-odds space with weights proportional to each source's DEV
                                reliability (2*AUROC-1), i.e. a reliability-weighted product-of-experts
  Proposed fusion (no acq.)     A5: four scores, pooled logistic + per-leaf offsets (existing table v5_A5) = the deployed evidence layer
  Complete proposed fusion      A5 + detector-conditioned information-gain acquisition (answers identical by the answer-preservation theorem;
                                source calls and latency differ)
Decision: the decision family with the member and operating point selected on DEV by the rule the locked confirmatory script executed
(full-DEV accuracy, ties by family order then name), so the A5 rows reproduce the confirmatory numbers exactly.
Metrics: three-state accuracy (PartialMix-V5) / forced accuracy (Bool-V5); incorrect determinate decisions = determinate (YES/NO) answers that
are wrong, as % of all questions; determinate coverage = % YES/NO answers. Table B: agreement stratum = questions whose relevant leaves are
decided identically (at 1/2) by the MLLM-only and the detector-only tables, disagreement stratum = the rest; source-removal robustness =
TEST accuracy after refitting the method without the detector sources and without the MLLM source (worst of the two; '--' when the method
has a single source); source calls = MLLM leaf queries per question (+ detector passes per image); latency = median W1 seconds per image from
the equal-caching cost run where that pipeline was measured (v5_cost.json), otherwise not measured.
Usage: python3 v5_fusion_tables.py  -> GROUND_V5/results/v5_fusion_tables.json (+ printed tables)"""
import json, os, sys, collections, time
import numpy as np
ROOT = "/home/tahirahmad/GROUND_project"; V5 = f"{ROOT}/GROUND_V5"; sys.path.insert(0, f"{V5}/code"); sys.path.insert(0, f"{ROOT}/GROUND_V3/code"); sys.path.insert(0, f"{ROOT}/GROUND_V4")
from ground_v5.decide import Agg, leaves_of, next_leaf
from ground_v5.family import Family, metrics3, family_rank as _frank
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula, _miss_leaf
from ground_onto.exact_sat import exact_value
from ground_onto.semantics import T, F, U
W = f"{ROOT}/experiments/ground_vnext_20261010T021748Z"; OV = f"{W}/ontocontrol/v5"; CFG = json.load(open(f"{V5}/prereg/v5_rule_config.json"))
src = open(f"{V5}/code/v5_evidence.py").read(); sys.argv = ["v5_evidence.py", "v5"]; G = {"__name__": "v5_fusion"}; exec(src[:src.index("OUT = {\"set\"")], G)
LEAVES, GOLD, DEV, TEST, FEAT, fit, sig, auroc = G["LEAVES"], G["GOLD"], G["DEVr"], G["TESTr"], G["FEAT"], G["fit"], G["sig"], G["auroc"]
M7, OWL, TIL, GD = G["M7"], G["OWL"], G["TIL"], G["GD"]; IMGS = DEV + TEST
SRC = {"margin": lambda i, c: M7[i][c], "owl": lambda i, c: OWL[i].get(c, 0.0), "tiles": lambda i, c: TIL[i].get(c, 0.0), "gdino": lambda i, c: GD[i].get(c, 0.0)}
def table(pv): return {i: {c: float(pv(i, c)) for c in LEAVES} for i in IMGS}
def logistic_table(sources):
    pv, _ = fit(lambda i, c: [SRC[s](i, c) for s in sources]); return table(pv)
def gbm_table(sources):
    from sklearn.ensemble import HistGradientBoostingClassifier
    LI = {c: k for k, c in enumerate(LEAVES)}
    X = np.array([[SRC[s](i, c) for s in sources] + [LI[c]] for i in DEV for c in LEAVES]); y = np.array([c in GOLD[i] for i in DEV for c in LEAVES])
    m = HistGradientBoostingClassifier(categorical_features=[len(sources)], max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0).fit(X, y)
    Xa = np.array([[SRC[s](i, c) for s in sources] + [LI[c]] for i in IMGS for c in LEAVES]); pa = m.predict_proba(Xa)[:, 1]
    k = 0; out = {}
    for i in IMGS:
        out[i] = {}
        for c in LEAVES: out[i][c] = float(np.clip(pa[k], 1e-6, 1 - 1e-6)); k += 1
    return out
def reliability_table(sources):
    per = {s: logistic_table([s]) for s in sources}
    w = {s: max(0.0, 2 * auroc([per[s][i][c] for i in DEV for c in LEAVES], [c in GOLD[i] for i in DEV for c in LEAVES]) - 1) for s in sources}
    z = sum(w.values()) or 1.0; w = {s: v / z for s, v in w.items()}
    lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return {i: {c: float(sig(sum(w[s] * lo(per[s][i][c]) for s in sources))) for c in LEAVES} for i in IMGS}, w
load = lambda v: {int(i): x for i, x in json.load(open(f"{OV}/calib/v5_{v}.json")).items()}
ALL = ["margin", "owl", "tiles", "gdino"]; DETS = ["owl", "tiles", "gdino"]
t0 = time.time(); print("fitting tables ...", flush=True)
TABLES = {"MLLM only": {"full": load("MLLM"), "sources": ["margin"]},
          "OWLv2 only": {"full": logistic_table(["owl"]), "sources": ["owl"]},
          "Existing logistic fusion (A4)": {"full": load("A4"), "no_det": logistic_table(["margin"]), "no_mllm": logistic_table(["owl"]), "sources": ["margin", "owl"]},
          "Strong conventional fusion (GBM)": {"full": gbm_table(ALL), "no_det": gbm_table(["margin"]), "no_mllm": gbm_table(DETS), "sources": ALL},
          "Reliability-aware baseline": {"full": reliability_table(ALL)[0], "no_det": reliability_table(["margin"])[0], "no_mllm": reliability_table(DETS)[0], "sources": ALL},
          "Proposed fusion without acquisition (A5)": {"full": load("A5"), "no_det": logistic_table(["margin"]), "no_mllm": load("DET"), "sources": ALL}}
TABLES["Complete proposed fusion (A5 + acquisition)"] = {"full": TABLES["Proposed fusion without acquisition (A5)"]["full"], "sources": ALL, "acq": True}
print(f"tables ready ({time.time() - t0:.0f}s)", flush=True)
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}; tb = lambda Uo: {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
ld = lambda sp, sfx, P: [q for q in map(json.loads, open(f"{OV}/{sp}_user_{sfx}.jsonl")) if q["image_id"] in P]
def rank(n): return _frank(CFG, n)
def select(P, FORMS, qd, mode):
    fam = Family(CFG, lambda i, c: P[i][c], FORMS, LEAVES); C, _, _ = (fam._select_three if mode == "three" else fam._select_forced)(qd, DEV)
    order = sorted(C, key=lambda n: (-round(C[n][0], 12), rank(n), n)); return C, order[0], fam
def evaluate(P, FORMS, qd, qt, mode):
    C, sel, fam = select(P, FORMS, qd, mode); pred = list(C[sel][2](qt))
    if mode == "three":
        ok = np.array([a == q["gold3"] for a, q in zip(pred, qt)], float); det = np.array([a != "UNKNOWN" for a in pred], float)
        return {"member": sel, "op": C[sel][1], "acc": 100 * float(ok.mean()), "incorrect_determinate_pct": 100 * float(np.mean(det * (1 - ok))), "determinate_coverage_pct": 100 * float(det.mean())}, ok, pred, fam, C
    pb = np.asarray(pred, bool); ok = (pb == np.array([q["gold"] for q in qt])).astype(float)
    return {"member": sel, "op": C[sel][1], "acc": 100 * float(ok.mean()), "incorrect_determinate_pct": 100 * float(1 - ok.mean()), "determinate_coverage_pct": 100.0}, ok, pred, fam, C
# detector-conditioned information-gain acquisition (same construction as the confirmatory HV5-5 block: band-member oracle, DEV-binned prior)
PREV = {c: float(np.mean([c in GOLD[i] for i in DEV])) for c in LEAVES}
def acquisition(P, FORMS, qt, fam, C):
    BLO, BHI = C["band"][1]["band"]; dec = lambda i: fam.dec(i, BLO, BHI)
    ds = np.array([OWL[i].get(c, 0.0) for i in DEV for c in LEAVES]); dd = [dec(i)[c] for i in DEV for c in LEAVES]
    edges = np.unique(np.quantile(ds, np.linspace(0, 1, 21))[1:-1]); cnt = np.zeros((len(edges) + 1, 3)) + 0.5
    for s_, d_ in zip(ds, dd): cnt[int(np.searchsorted(edges, s_, side="right")), {T: 0, F: 1, U: 2}[d_]] += 1
    PB = cnt / cnt.sum(1, keepdims=True)
    def prior(i, c): pt, pf, pu = PB[int(np.searchsorted(edges, OWL[i].get(c, 0.0), side="right"))]; return pt / (pt + pf)
    ns, agree = [], 0
    for q in qt:
        f = FORMS[q["category"]]; full = dec(q["image_id"]); refv = eval3(f, full, "exact"); L = leaves_of(f); acq = {}; n = 0
        st = lambda: {c: acq.get(c, U) for c in L}; v = eval3(f, st(), "exact"); pr = {c: prior(q["image_id"], c) for c in LEAVES}
        while v == U and len(acq) < len(L):
            nxt = next_leaf(f, acq, pr); acq[nxt] = full[nxt]; n += 1; v = eval3(f, st(), "exact")
        ns.append(n); agree += (v == refv)
    return float(np.mean(ns)), f"{agree}/{len(qt)}"
COST = json.load(open(f"{V5}/results/v5_cost.json"))["summary_seconds"]
LAT = {"MLLM only": COST["W1_onto_batched_mllm"]["median"], "Proposed fusion without acquisition (A5)": COST["W1_onto_batched_full"]["median"], "Complete proposed fusion (A5 + acquisition)": COST["W1_onto_acq_full"]["median"]}
OUT = {"status": "exploratory, post-hoc; DEV-only selection with the executed confirmatory rule; TEST scored once per row", "benchmarks": {}}
for bench, sfx, mode in (("PartialMix-V5", "partialmix", "three"), ("Bool-V5", "boolv3", "forced")):
    P0 = TABLES["MLLM only"]["full"]; Uo = json.load(open(f"{OV}/user_ontology_{sfx}.json")); C_ = Compiler(tb(Uo), LEAVES); qd, qt = ld("dev", sfx, P0), ld("test", sfx, P0)
    FORMS = {q["category"]: concept_formula(C_, q["category"]) for q in qd + qt}
    PM, PD = TABLES["MLLM only"]["full"], TABLES["Proposed fusion without acquisition (A5)"]["no_mllm"]   # MLLM-only vs detector-only crisp decisions
    agree_q = np.array([all((PM[q["image_id"]][c] > 0.5) == (PD[q["image_id"]][c] > 0.5) for c in leaves_of(FORMS[q["category"]])) for q in qt])
    R = {}
    for name, tabs in TABLES.items():
        t1 = time.time(); m, ok, pred, fam, C = evaluate(tabs["full"], FORMS, qd, qt, mode)
        m["agreement_stratum_acc"] = 100 * float(ok[agree_q].mean()); m["disagreement_stratum_acc"] = 100 * float(ok[~agree_q].mean()) if (~agree_q).any() else None
        rem = {}
        for k in ("no_det", "no_mllm"):
            if k in tabs: rem[k] = evaluate(tabs[k], FORMS, qd, qt, mode)[0]["acc"]
        m["source_removal"] = rem; m["source_removal_worst_acc"] = min(rem.values()) if rem else None
        nl = np.array([len(leaves_of(FORMS[q["category"]])) for q in qt]); det_passes = len([s for s in tabs["sources"] if s != "margin"])
        m["mllm_queries_per_question"] = float(nl.mean()) if "margin" in tabs["sources"] else 0.0; m["detector_passes_per_image"] = det_passes
        if tabs.get("acq"):
            mq, ag = acquisition(tabs["full"], FORMS, qt, fam, C); m["mllm_queries_per_question"] = mq; m["acquisition_agreement"] = ag
        m["latency_w1_median_s"] = LAT.get(name)
        R[name] = m; print(f"  {bench} | {name:44s} {m['member']:16s} acc {m['acc']:.2f} inc.det {m['incorrect_determinate_pct']:.2f} cov {m['determinate_coverage_pct']:.1f} agree {m['agreement_stratum_acc']:.2f} disagree {m['disagreement_stratum_acc']} removal {m['source_removal_worst_acc']} calls {m['mllm_queries_per_question']:.2f}+{det_passes} ({time.time() - t1:.0f}s)", flush=True)
    OUT["benchmarks"][bench] = {"n_test": len(qt), "n_dev": len(qd), "agreement_stratum_n": int(agree_q.sum()), "disagreement_stratum_n": int((~agree_q).sum()), "methods": R}
json.dump(OUT, open(f"{V5}/results/v5_fusion_tables.json", "w"), indent=1); print("wrote v5_fusion_tables.json")
