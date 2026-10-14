"""V3 POST-HOC (exploratory, NOT pre-registered) analyses on the V3 TEST data, run after v3_heldout.py. Nothing here is selected on TEST:
every band / threshold / policy is the DEV-selected one from v3_heldout.py, recomputed identically by exec'ing that script's preamble.
  1. PartialMix status-aware hybrid control: B1-c-open binary, NO read as UNKNOWN only when the compiled concept is PARTIAL (uses our compiler's status).
  2. Crisp-threshold ablation (tau_lo = tau_hi, selected on DEV): PartialMix three-state and Bool-V3 forced.
  3. Certificates on V3 TEST (PartialMix, Bool-V3): generate + independent verification, timing, witness sizes.
  4. Bool-V3 per held-out template: V3 vs B1-c vs B2-32B-CoT (controlled).
  5. Error taxonomy on V3 TEST (V3 and B2-32B-CoT on Bool-V3; V3 on PartialMix).
Writes GROUND_V3/results/TABLE_DATA/v3_posthoc.json."""
import json, time, collections
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"
src = open(V3 + "/code/evaluation/v3_heldout.py").read()
G = {"__name__": "v3_posthoc"}; exec(src[:src.index("# ======================= HV3-1")].replace('json.dump(OUT', '(lambda *a, **k: None)(OUT'), G)
from ground_onto.certificate import make_certificate, verify
from ground_onto.decide import decide, concept_formula, eval3
from ground_onto.exact_sat import equivalent
from ground_onto.semantics import T, F, U
qt, qd, bt, bd = G["qt"], G["qd"], G["bt"], G["bd"]; CPM, CB = G["CPM"], G["CB"]; DEC, p, LEAVES, GOLD = G["DEC"], G["p"], G["LEAVES"], G["GOLD"]
best, blo, bhi, bpol = G["best"], G["blo"], G["bhi"], G["bpol"]; metrics, pboot = G["metrics"], G["pboot"]; IC, K = G["IC"], G["K"]
OUT = {"status": "post-hoc exploratory analyses on V3 TEST (after the single confirmatory run); not pre-registered"}
# 1. status-aware hybrid
tau = G["OUTPM"]["incontext_threshold_dev"]; binp = ["YES" if IC[K(q)]["m_bin"] > tau else "NO" for q in qt]
part = {c: CPM.R[c].status == "partial" for c in {q["category"] for q in qt}}
hyb = [("UNKNOWN" if (a == "NO" and part[q["category"]]) else a) for a, q in zip(binp, qt)]
pm_v3 = G["pm_v3"]; imgs = [q["image_id"] for q in qt]; cats = [q["category"] for q in qt]
ref = np.array([a == q["gold3"] for a, q in zip(pm_v3, qt)], float); c = np.array([a == q["gold3"] for a, q in zip(hyb, qt)], float)
OUT["PartialMix_status_hybrid"] = {**metrics(hyb, qt), "vs_v3": pboot(ref - c, imgs, cats), "share_partial_concepts": float(np.mean(list(part.values())))}
# 2. crisp threshold ablation
LOWS = G["LOWS"]
def acc3(pred, qs): return float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
tc = max(LOWS + [0.5], key=lambda t: (acc3(G["v3_three"](qd, t, t), qd), -t)); crisp_pm = G["v3_three"](qt, tc, tc)
OUT["PartialMix_crisp"] = {"tau": tc, **metrics(crisp_pm, qt)}
REF = G["REF"]; gb = G["gb"]; ans, force = G["ans"], G["force"]
bb = None
for t in LOWS + [0.5]:
    a_ = ans(REF, bd, t, t); acc = np.mean([(a == "YES") == q["gold"] for a, q in zip(a_, bd)])
    if bb is None or acc > bb[0] + 1e-12: bb = (acc, t)
pcr = np.array([a == "YES" for a in ans(REF, bt, bb[1], bb[1])]); OUT["BoolV3_crisp"] = {"tau": bb[1], "acc": 100 * float(np.mean(pcr == gb)), "banded_acc": G["OB"]["methods"]["GROUND-ONTO V3"]["acc"]}
# 3. certificates on V3 TEST
def tbx(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def certs(C, Uo, qs, band):
    tb = tbx(Uo); n = ok = err = 0; gen = []; ver = []; wit = []; ans_ = collections.Counter()
    for q in qs:
        d = DEC(q["image_id"], *band); sc = {c: p(q["image_id"], c) for c in LEAVES}
        t0 = time.perf_counter(); cert = make_certificate(C, q["category"], d, scores=sc, band=band); gen.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter(); v = verify(cert, tb, LEAVES, d, scores=sc, band=band); ver.append(1000 * (time.perf_counter() - t0))
        n += 1; ok += bool(v); err += cert["answer"] == "ERROR"; ans_[cert["answer"]] += 1
        if cert["answer"] in ("YES", "NO"): wit.append(len(cert.get("witness") or []))
    return {"n": n, "verified": ok, "answers_error": err, "answers": dict(ans_), "gen_ms_median": float(np.median(gen)), "gen_ms_p95": float(np.percentile(gen, 95)),
            "ver_ms_median": float(np.median(ver)), "ver_ms_p95": float(np.percentile(ver, 95)), "mean_witness": float(np.mean(wit)) if wit else None}
OUT["certificates_V3_TEST"] = {"PartialMix": certs(CPM, G["PM"], qt, tuple(best)), "Bool-V3": certs(CB, G["BV"], bt, (blo, bhi))}
# 4. per template
BL = G["BL"]; t_ = G["fit_tau"]([BL["dev"][(q["image_id"], q["category"])]["m_B1_compiled"] for q in bd], [q["gold"] for q in bd])
b1c = np.array([BL["test"][(q["image_id"], q["category"])]["m_B1_compiled"] > t_ for q in bt]); FORM = G["FORM"]
pc = force(ans(FORM, bt, blo, bhi), bpol); pv3 = G["pv3"]; fam = [q["family"] for q in bt]
OUT["BoolV3_per_template"] = {t: {"n": int(sum(f == t for f in fam)), "n_concepts": len({q["category"] for q in bt if q["family"] == t}),
                                  "v3": 100 * float(np.mean([pv3[i] == gb[i] for i in range(len(bt)) if fam[i] == t])),
                                  "b1c": 100 * float(np.mean([b1c[i] == gb[i] for i in range(len(bt)) if fam[i] == t])),
                                  "b2cot": 100 * float(np.mean([pc[i] == gb[i] for i in range(len(bt)) if fam[i] == t])),
                                  "b2cot_correct_formulas": f"{sum(equivalent(FORM[c], REF[c]) for c in {q['category'] for q in bt if q['family'] == t} if FORM.get(c) is not None)}/{len({q['category'] for q in bt if q['family'] == t})}"}
                            for t in sorted(set(fam))}
# 5. error taxonomy
def tax(forms, qs, lo, hi, pol, three=False):
    cnt = collections.Counter()
    for q in qs:
        f = forms(q["category"]); d = DEC(q["image_id"], lo, hi); oracle = {c: (T if c in GOLD[q["image_id"]] else F) for c in LEAVES}
        if f is None:
            if (q["gold"] if not three else q["gold3"] == "NO") is not (False if not three else True): cnt["ontology-interpretation (unparsable)"] += 1
            continue
        a = eval3(f, d, "exact")
        if three: out = {T: "YES", F: "NO", U: "UNKNOWN"}[a]; wrong = out != q["gold3"]
        else: wrong = ((a == T) or (a == U and pol == "YES")) != q["gold"]
        if not wrong: continue
        r = REF.get(q["category"]) if not three else concept_formula(CPM, q["category"])
        if not three and not equivalent(f, r): cnt["ontology-interpretation (wrong formula)"] += 1; continue
        if any(d[c] != U and d[c] != oracle[c] for c in G["H"]["_leaves_of"](f) if c in d): cnt["evidence error (wrong leaf decision)"] += 1
        elif a == U: cnt["undetermined evidence (UNKNOWN / U-policy)"] += 1
        else: cnt["other"] += 1
    return {"n": len(qs), "errors": dict(cnt), "error_rate_pct": 100 * sum(cnt.values()) / len(qs)}
OUT["error_taxonomy_V3_TEST"] = {"Bool-V3 GROUND-ONTO V3": tax(lambda c: REF[c], bt, blo, bhi, bpol), "Bool-V3 B2-32B-CoT (controlled)": tax(lambda c: FORM.get(c), bt, blo, bhi, bpol),
                                 "PartialMix GROUND-ONTO V3": tax(lambda c: concept_formula(CPM, c), qt, best[0], best[1], None, three=True)}
# 6. evidence-source ablation: MLLM margin only, p = sigmoid(margin) (no detector, no calibrator), band/policy re-selected on DEV with the same grid
PQ = G["PQ"]; sigm = lambda z: 1 / (1 + np.exp(-z))
def pm_(i, c): return float(sigm(PQ[i][c]))
def DECm(i, lo, hi): return {c: (T if pm_(i, c) > hi else F if pm_(i, c) <= lo else U) for c in LEAVES}
allm = np.array([pm_(i, c) for i in G["devimgs"] for c in LEAVES]); LOWm = sorted(set(np.quantile(allm, np.linspace(0.80, 0.99, 25)).round(4)))
GRIDm = [(lo, hi) for lo in LOWm for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]
three = lambda qs, lo, hi: [decide(CPM, q["category"], DECm(q["image_id"], lo, hi))[0] for q in qs]
bm = max(GRIDm, key=lambda b: (acc3(three(qd, *b), qd), -b[0])); OUT["PartialMix_mllm_only"] = {"band": list(bm), **metrics(three(qt, *bm), qt)}
def ansm(qs, lo, hi): return [{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(REF[q["category"]], DECm(q["image_id"], lo, hi), "exact")] for q in qs]
bbm = None
for lo, hi in GRIDm:
    a_ = ansm(bd, lo, hi)
    for pol in ("YES", "NO"):
        acc = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, bd)])
        if bbm is None or acc > bbm[0] + 1e-12: bbm = (acc, lo, hi, pol)
pm_b = force(ansm(bt, bbm[1], bbm[2]), bbm[3]); OUT["BoolV3_mllm_only"] = {"band": [bbm[1], bbm[2], bbm[3]], "acc": 100 * float(np.mean(pm_b == gb))}
pk = np.array([((a == T) or (a == U and bpol == "YES")) for a in (eval3(REF[q["category"]], DEC(q["image_id"], blo, bhi), "kleene") for q in bt)])
OUT["BoolV3_kleene"] = {"acc": 100 * float(np.mean(pk == gb)), "answers_differ_from_exact": int(sum(pk != G["pv3"]))}
print(json.dumps(OUT, indent=1, default=float)[:4000])
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_posthoc.json", "w"), indent=1, default=float)
