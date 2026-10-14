"""V3 POST-HOC round 3 (after the second internal review; exploratory). Operating points selected on DEV only.
  1. Unrestricted band: (tau_lo, tau_hi) over DEV-probability quantiles 0.02..0.98 (49 points) with tau_lo <= tau_hi (crisp included), instead of the
     pre-registered grid whose tau_hi >= 0.5.
  2. Determinacy + probability hybrid: keep GROUND-ONTO V3's exact answer whenever it is determinate under its (pre-registered) band; resolve only the
     UNKNOWN cases with weighted model counting (PartialMix: lower/upper bounds over external names, thresholds a >= b; Bool-V3: P > t).
  3. Certificate tampering on V3 TEST: for YES/NO certificates flip one witness decision in the store and move one recorded leaf's evidence score into
     the band; for UNKNOWN certificates flip one certified determined decision in the store; for every certificate edit the concept's definition.
Writes GROUND_V3/results/TABLE_DATA/v3_posthoc4.json."""
import json, copy, random, collections
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; src = open(V3 + "/code/evaluation/v3_heldout.py").read()
G = {"__name__": "v3_posthoc4"}; exec(src[:src.index("# ======================= HV3-1")].replace('json.dump(OUT', '(lambda *a, **k: None)(OUT'), G)
from ground_onto.decide import _miss_leaf
P2src = open(V3 + "/code/evaluation/v3_posthoc2.py").read(); W = {"np": np, "collections": collections, "_miss_leaf": _miss_leaf}
exec(P2src[P2src.index("def occ("):P2src.index("PRI = lambda")], W)                      # wmc / bounds helpers, unchanged
from ground_onto.decide import concept_formula, eval3, decide
from ground_onto.certificate import make_certificate, verify
from ground_onto.semantics import T, F, U
qt, qd, bt, bd, CPM, CB, REF, p, LEAVES = G["qt"], G["qd"], G["bt"], G["bd"], G["CPM"], G["CB"], G["REF"], G["p"], G["LEAVES"]
metrics, pboot, gb, DEC, ans, force = G["metrics"], G["pboot"], G["gb"], G["DEC"], G["ans"], G["force"]
OUT = {"status": "post-hoc round 3 (after the second internal review); exploratory"}
imgs_pm = [q["image_id"] for q in qt]; cats_pm = [q["category"] for q in qt]; imgs_b = [q["image_id"] for q in bt]; cats_b = [q["category"] for q in bt]
ref_pm = np.array([a == q["gold3"] for a, q in zip(G["pm_v3"], qt)], float); ref_b = (G["pv3"] == gb).astype(float)
# 1. unrestricted band
allp = np.array([p(i, c) for i in G["devimgs"] for c in LEAVES]); Q = sorted(set(np.quantile(allp, np.linspace(0.02, 0.98, 49)).round(4)) | {0.5})
GRID = [(lo, hi) for lo in Q for hi in Q if hi >= lo]
acc3 = lambda pred, qs: float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
three = lambda qs, lo, hi: [decide(CPM, q["category"], DEC(q["image_id"], lo, hi))[0] for q in qs]
bpm = max(GRID, key=lambda b: (acc3(three(qd, *b), qd), b[1] - b[0], -b[0])); pr = three(qt, *bpm)
OUT["PartialMix_unrestricted_band"] = {"band": list(bpm), **metrics(pr, qt), "vs_v3": pboot(ref_pm - np.array([a == q["gold3"] for a, q in zip(pr, qt)], float), imgs_pm, cats_pm)}
best = None
for lo, hi in GRID:
    a_ = ans(REF, bd, lo, hi)
    for pol in ("YES", "NO"):
        acc = np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(a_, bd)])
        if best is None or acc > best[0] + 1e-12: best = (acc, lo, hi, pol)
pb = force(ans(REF, bt, best[1], best[2]), best[3])
OUT["BoolV3_unrestricted_band"] = {"band": [best[1], best[2], best[3]], "acc": 100 * float(np.mean(pb == gb)), "vs_v3": pboot(ref_b - (pb == gb).astype(float), imgs_b, cats_b)}
print("band", OUT["PartialMix_unrestricted_band"]["acc3"], OUT["BoolV3_unrestricted_band"]["acc"], flush=True)
# 2. determinacy + probability hybrid
PRI = lambda i: {c: p(i, c) for c in LEAVES}
v3d = three(qd, *G["best"]); v3t = G["pm_v3"]
Bd = [W["bounds"](concept_formula(CPM, q["category"]), PRI(q["image_id"])) if a == "UNKNOWN" else None for a, q in zip(v3d, qd)]
Bt = [W["bounds"](concept_formula(CPM, q["category"]), PRI(q["image_id"])) if a == "UNKNOWN" else None for a, q in zip(v3t, qt)]
def hyb(v3a, B, a_, b_): return [x if x != "UNKNOWN" else ("YES" if bb[0] > a_ else "NO" if bb[1] <= b_ else "UNKNOWN") for x, bb in zip(v3a, B)]
qs_ = sorted(set(np.quantile([x for bb in Bd if bb for x in bb], np.linspace(0.02, 0.98, 49)).round(4)) | {0.5, 1.01, -0.01})
ab = max(((a_, b_) for a_ in qs_ for b_ in qs_ if b_ <= a_), key=lambda z: (acc3(hyb(v3d, Bd, *z), qd), z[0] - z[1]))
hp = hyb(v3t, Bt, *ab)
OUT["PartialMix_hybrid"] = {"a_b": [float(ab[0]), float(ab[1])], **metrics(hp, qt), "vs_v3": pboot(ref_pm - np.array([a == q["gold3"] for a, q in zip(hp, qt)], float), imgs_pm, cats_pm),
                            "changed_vs_v3": int(sum(a != b for a, b in zip(hp, v3t)))}
blo, bhi = G["blo"], G["bhi"]
vbd = ans(REF, bd, blo, bhi); vbt = ans(REF, bt, blo, bhi)
Pd = [W["wmc"](REF[q["category"]], PRI(q["image_id"])) if a == "UNKNOWN" else None for a, q in zip(vbd, bd)]
Pt = [W["wmc"](REF[q["category"]], PRI(q["image_id"])) if a == "UNKNOWN" else None for a, q in zip(vbt, bt)]
cand = sorted(set(np.quantile([x for x in Pd if x is not None], np.linspace(0.02, 0.98, 49)).round(4)) | {0.5})
def hb(v, P_, t): return np.array([(a == "YES") if a != "UNKNOWN" else (x > t) for a, x in zip(v, P_)])
tb = max(cand, key=lambda t: (np.mean(hb(vbd, Pd, t) == np.array([q["gold"] for q in bd])), -abs(t - 0.5))); hb_t = hb(vbt, Pt, tb)
OUT["BoolV3_hybrid"] = {"t": float(tb), "acc": 100 * float(np.mean(hb_t == gb)), "vs_v3": pboot(ref_b - (hb_t == gb).astype(float), imgs_b, cats_b),
                        "unknown_resolved": int(sum(a == "UNKNOWN" for a in vbt))}
print("hybrid", OUT["PartialMix_hybrid"]["acc3"], OUT["BoolV3_hybrid"]["acc"], flush=True)
# 3. tampering on V3 TEST certificates
def tbx(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
def tamper(C, Uo, qs, band, seed):
    tb_ = tbx(Uo); rng = random.Random(seed); st = collections.Counter()
    for q in qs:
        d = DEC(q["image_id"], *band); sc = {c: p(q["image_id"], c) for c in LEAVES}; cert = make_certificate(C, q["category"], d, scores=sc, band=band)
        st["n"] += 1; st["verified"] += verify(cert, tb_, LEAVES, d, scores=sc, band=band)
        recs = cert.get("witness") if cert["answer"] in ("YES", "NO") else cert.get("known")
        if recs:
            w = rng.choice(recs); d2 = dict(d); d2[w["leaf"]] = {T: F, F: T}[w["value"]]
            k = "decision_" + ("yesno" if cert["answer"] in ("YES", "NO") else "unknown"); st[k + "_applicable"] += 1; st[k + "_detected"] += not verify(cert, tb_, LEAVES, d2, scores=sc, band=band)
            s2 = dict(sc); s2[w["leaf"]] = (band[0] + band[1]) / 2; st["score_applicable"] += 1; st["score_detected"] += not verify(cert, tb_, LEAVES, d, scores=s2, band=band)
        t2 = copy.deepcopy(tb_); d_ = t2[q["category"]]
        if "rules" in d_ and len(d_["rules"][0]["of"]) > 1: d_["rules"][0]["of"] = d_["rules"][0]["of"][1:]
        elif "formula" in d_:
            k0 = next(iter(d_["formula"]))
            if k0 in ("and", "or") and len(d_["formula"][k0]) > 1: d_["formula"][k0] = d_["formula"][k0][1:]
            else: d_["formula"] = {"not": d_["formula"]}
        else: t2 = None
        if t2 is not None: st["ontology_applicable"] += 1; st["ontology_detected"] += not verify(cert, t2, LEAVES, d, scores=sc, band=band)
    return dict(st)
OUT["tamper_V3_TEST"] = {"PartialMix": tamper(CPM, G["PM"], qt, tuple(G["best"]), 7), "Bool-V3": tamper(CB, G["BV"], bt, (blo, bhi), 8)}
print(json.dumps(OUT["tamper_V3_TEST"]))
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_posthoc4.json", "w"), indent=1, default=float)
